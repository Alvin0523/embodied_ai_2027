"""Assisted floor transfer. Replay one known raised grip, then use live W12.

Only development runs from the assisted 92912 comparison are eligible.
A failed replay never hands off. Score events are read after simulation.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

import numpy as np
from phase_sponge_hold import SpongeHold
from phase_advance import aligned, green, CAMS

ROOT = Path("out/recheck/frontier-wipe")
SOURCE = Path("out/recheck/phase-advance/92912")
# These fingerprints extend through the raised grip, including the exact
# post-release controller and sponge close from that specific source.
RECORDS = (
    (3, 5962, 2976, "3b79593c2ffbe02389931e4a566e5b9889b66dbd022e09dffca73f3879e2ca08"),
    (4, 6361, 1440, "03070ce21602349264787e9aa162c67d0bfed3a75ba2c34c7940b87e9b100e44"),
)
STRIDE = 4
RAISE_TICKS = 124


def read(path):
    return json.loads(path.read_text())


def ordered(row, hits, cut):
    return (hits.get('1b_lid_stable_open', np.inf) <
            hits.get('2_part_lifted_1cm', -1) < row['release_tick']/50 <=
            hits.get('3_part_in_box_stable', -1) <= row['permit']/50 <=
            row['next_grip']/50 < hits.get('4a_sponge_picked_up', -1) < cut/50)


def source(index):
    if not 0 <= index < 4:
        raise IndexError(index)
    number, scene, close, expected = RECORDS[index//2]
    folder = SOURCE / str(number)
    s = read(folder/'summary.json')
    cut = close + RAISE_TICKS
    assert s['trial'] == number and s['scene'] == scene and s['next_grip'] == close
    assert s['assisted'] and s['retained_candidate'] and not s['early'] and not s['lost']
    assert s['plausible_start'] and ordered(s, s['scores'], cut)
    origin = read(Path(s['source'])/'summary.json')
    assert origin['scene_seed'] == scene and not origin.get('assisted')
    assert origin['release_tick'] == s['release_tick'] and not origin['grip_lost']
    with np.load(folder/'trace.npz') as data:
        prefix = data['cmd'][:cut].astype('f')
    assert prefix.shape == (cut,20) and np.isfinite(prefix).all()
    assert sha256(prefix.tobytes()).hexdigest() == expected
    assert sha256(prefix[:s['cut']].tobytes()).hexdigest() == s['prefix_sha256']
    # W12 Anchor remembers the first closure as the interior position.
    # These inputs have exactly two verified closure edges and no regrasp.
    closed = prefix[:,15] < 0
    assert np.flatnonzero(closed & ~np.r_[False, closed[:-1]]).tolist() == [origin['grasp_tick'], close]
    assert np.flatnonzero(~closed & np.r_[False, closed[:-1]]).tolist() == [s['release_tick']]
    assert origin['grasp_tick'] < origin['carry_tick'] < s['release_tick']
    spec = read(Path('out/wipe/w12.json'))[index % 2]
    # Select only the fit and motion settings. Never use the old W12 prefix.
    spec.pop('source')
    assert spec['model'] == 0 and spec['ticks'] == 1320 and spec['anchor'] == 'onpolicy'
    assert spec['zone'] == 'right' and spec['min_samples'] == 6 and spec['seed'] == index % 2
    assert all(spec[k] for k in ('pivot','local_low','dwell','unload'))
    return folder, s, spec, prefix


class GripGate:
    """Use public wrist RGB, measured gripper and EEF height every four ticks."""
    def __init__(self, close):
        self.close = close
        self.hold = SpongeHold()
        self.previous = None
        self.samples = []
        with np.load('out/finish/sponge-motion.npz') as z:
            self.screen = z['screen']

    def observe(self, t, obs):
        if t < self.close - STRIDE:
            return
        image = obs[CAMS[2]]
        fresh = self.previous is not None and not np.array_equal(self.previous, image)
        self.previous = image.copy()
        if t < self.close:
            return
        detection = green(image) if fresh else None
        ok = aligned(detection, self.screen) if detection is not None else None
        angle = float(obs['gripper_pos'][1])
        height = float(obs['eef_pos'][1,2])
        # All commands from the validated sponge close onward are closed.
        label = self.hold.update(attempt_id=1, tick=t, close=True, gripper=angle,
                                 wrist_z=height, wrist_aligned=ok)
        self.samples.append(dict(tick=t, fresh=fresh, aligned=ok, angle=angle, height=height,
                                 state=label, detection=None if detection is None else detection.tolist()))

    def retained(self):
        recent = self.samples[-6:]
        return len(recent) == 6 and all(v['state'] == 'held' for v in recent)


class Transfer:
    """Wrap W12 without changing its motion model, dwell or withdrawal logic."""
    def __init__(self, wipe):
        self.wipe = wipe
        self.gate = GripGate(wipe.close)
        self.passed = False

    def predict(self, obs):
        w = self.wipe
        t = len(w.cmd) * STRIDE
        self.gate.observe(t, obs)
        if t == w.cut:
            self.passed = self.gate.retained() and w.anchor.grips == 2 and w.anchor.first is not None
            if not self.passed:
                # The W12 failure path holds the prior pose and stops the base.
                w.failed = t
            print("Fresh raised grip at handoff", t, self.passed, flush=True)
        out = w.predict(obs)
        if t >= w.close:
            assert (out[:,15] < 0).all()
        if t >= w.cut and not self.passed:
            assert not w.log and (out[:,16:] == 0).all()
        return out


def run_trial(index):
    from wipe_trial import Wipe, Record, run, pending, atomic, W
    from wipe_anchor import Anchor
    from wipe_tilt import Pivot

    folder, source_row, spec, prefix = source(index)
    if not pending() or any((p/'STOP').exists() for p in (ROOT, ROOT.parent, W)):
        raise RuntimeError("Stopped or outside experiment window")
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True, exist_ok=False)
    wipe = Wipe(spec['model'], prefix, source_row['next_grip'])
    assert wipe.cut == len(prefix)
    wipe.anchor = Anchor(spec['anchor'], spec['seed'], clearance=spec['clearance'], zone=spec['zone'])
    wipe.anchor.local_low = spec['local_low']
    wipe.anchor.pivot = Pivot(spec['zone'])
    wipe.anchor.dwell = spec['dwell']
    wipe.anchor.unload_enabled = spec['unload']
    wipe.anchor.min_samples = spec['min_samples']
    live = Transfer(wipe)
    model = Record(live)
    limit = wipe.cut + spec['ticks']
    print("ASSISTED W12", folder, spec, "cut", wipe.cut, "limit", limit, flush=True)
    result = run(model,dst/'run',STRIDE,limit,rate=50,local_scene_seed=source_row['scene'])
    model.save(dst/'robot.npz', STRIDE)
    issued = np.concatenate(wipe.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued,log=np.asarray(wipe.log))
    np.save(dst/'anchor.npy',np.asarray(wipe.anchor.log))
    atomic(dst/'wrist-evidence.json',json.dumps(live.gate.samples,indent=2))
    # Post-run evaluation only. No event or simulator state enters the policy.
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    hits = {e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent = np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape == issued.shape and np.allclose(sent,issued,rtol=1e-5,atol=1e-5)
    assert np.array_equal(issued[:wipe.cut],prefix)
    valid = bool(live.passed and wipe.armed and ordered(source_row,hits,wipe.cut))
    # Require a full half-second of available live control before crediting any face.
    credited = [k for k,t in hits.items() if valid and k.startswith('4b_wipe_')
                and t >= wipe.cut/50+.50 and (wipe.failed is None or t < wipe.failed/50)]
    retained = bool(valid and wipe.failed is None and result['steps']==limit and live.gate.retained())
    summary = dict(assisted=True, trial=index, source=str(folder), scene=source_row['scene'],
                   prefix_sha256=sha256(prefix.tobytes()).hexdigest(), config=spec, cut=wipe.cut,
                   next_grip=wipe.close, armed=wipe.armed, fresh_handoff=live.passed,
                   valid=valid, lost=wipe.failed, scores=hits, credited=credited, steps=result['steps'],
                   limit=limit, contact_index=getattr(wipe.anchor,'contact_index',None),
                   withdraw_index=getattr(wipe.anchor,'withdraw',None), retained_candidate=retained,
                   floor_with_retention=retained and '4b_wipe_floor' in credited)
    atomic(dst/'summary.json', json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    if sys.argv[1:] == ['--check']:
        from frontier_wipe_check import check
        check()
    elif not sys.argv[1:]:
        run_trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError("Use --check or a Slurm array")

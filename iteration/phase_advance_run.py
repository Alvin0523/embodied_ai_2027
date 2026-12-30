"""ASSISTED ONLY. Paired command replay through release, fresh live control thereafter."""
from pathlib import Path
import json
import os
import sys
import hashlib

import numpy as np

ROOT = Path("out/recheck/phase-advance")
DATA = Path("out/approach-study/confirm")
# Development releases with prior sponge approach, positive grip and empty closure.
SOURCES = (("guardedC60/5-90903", 1217), ("guardedC62/1-90949", 5962),
           ("guardedC29/6-88102", 6361), ("guardedC50/4-89511", 3190))


def source(index):
    if not 0 <= index < 2 * len(SOURCES):
        raise IndexError(index)
    path, seed = SOURCES[index // 2]
    folder = DATA / path
    row = json.loads((folder / "summary.json").read_text())
    scores = row["scores"]
    release = row["release_tick"]
    assert row["scene_seed"] == seed and not row.get("assisted")
    assert not row["premature"] and not row.get("premature_sponge") and not row["grip_lost"]
    assert release > 0 and release % 4 == 0
    assert scores["1b_lid_stable_open"] < scores["2_part_lifted_1cm"] < release/50 <= scores["3_part_in_box_stable"]
    with np.load(folder / "trace.npz") as trace:
        cmd = trace["cmd"][:release+4].astype('f')
    assert cmd.shape == (release+4, 20) and np.isfinite(cmd).all()
    assert (cmd[release:, 15] > 0).all() and cmd[release-1, 15] < 0
    return folder, seed, release, cmd


def monitor(record, issued, close, rows):
    from phase_sponge_hold import SpongeHold
    if close is None:
        return []
    check = SpongeHold()
    labels = []
    for i in range(close // 4, len(record.rows)):
        _, pos, _, grip, _ = record.rows[i]
        tick = 4*i
        labels.append(check.update(attempt_id=1, tick=tick, gripper=grip[1],
                                   wrist_z=pos[1, 2], close=issued[tick, 15] < 0,
                                   wrist_aligned=rows.get(tick)))
    return labels


def trial(index):
    from sponge_next import After, Record, run, evidence, pending, atomic, CAMS
    from packing_continuity import ContinuousSeat
    from phase_advance import FinalDescent, aligned, green

    folder, seed, release, cmd = source(index)
    candidate = bool(index % 2)
    if not pending() or (ROOT / 'STOP').exists() or (Path("out/recheck") / 'STOP').exists():
        raise RuntimeError("Stopped or outside the experiment window")
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True, exist_ok=False)
    wrist = {}
    wrist_evidence = []

    class Measured(After):
        last_image = None

        def predict(self, obs):
            t = 4 * len(self.cmd)
            out = super().predict(obs)
            if t >= len(self.prefix):
                image = obs[CAMS[2]]
                fresh = self.last_image is not None and not np.array_equal(image, self.last_image)
                self.last_image = image.copy()
                if self.policy.close_tick is not None:
                    blob = green(image)
                    wrist[t] = aligned(blob, self.policy.sponge.screen) if fresh and blob is not None else None
                    wrist_evidence.append(dict(tick=t, fresh=fresh, aligned=wrist[t],
                        detection=None if blob is None else blob.tolist(),
                        gripper=float(obs["gripper_pos"][1]), wrist_z=float(obs["eef_pos"][1, 2])))
            return out

    model = Measured(cmd, release, False)
    p = model.policy
    p.seat = ContinuousSeat()
    if candidate:
        p.sponge = FinalDescent()
    p.sponge.confirm_wrist = True
    agent = Record(model)
    steps = release + 1040
    print("ASSISTED", folder, seed, index, "bounded" if candidate else "confirm", flush=True)
    res = run(agent, dst / 'run', 4, steps, rate=50, local_scene_seed=seed)
    agent.save(dst / 'robot.npz', 4)
    # All simulator event data enter here, after policy execution.
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    hits = {e['point']: e['sim_time_s'] for e in events if e['type'] == 'score_point'}
    sent = np.array([e['values'] for e in events if e['type'] == 'action'])
    issued = np.concatenate(model.cmd)[:res['steps']]
    assert np.array_equal(issued[:len(cmd)], cmd)
    assert sent.shape == issued.shape and np.allclose(sent, issued, rtol=1e-5, atol=1e-5)
    permit, close = p.allow_tick, p.close_tick
    if permit is not None:
        assert permit >= release + 104 and not p.seat.lost
    if close is not None:
        assert permit is not None and close >= permit and (issued[close:, 15] < 0).all()
    assert (issued[release:close, 15] > 0).all()
    credit = hits.get('3_part_in_box_stable')
    valid = (credit is not None and hits.get('1b_lid_stable_open', 1e6) <
             hits.get('2_part_lifted_1cm', -1) < release / 50 <= credit)
    labels = monitor(agent, issued, close, wrist)
    np.savez(dst / 'trace.npz', cmd=issued, post=np.array(p.log))
    for name, values in [('seat-evidence', p.seat.log), ('approach-sponge', p.sponge.history),
                         ('sponge-control', p.sponge.log)]:
        np.save(dst / (name+'.npy'), np.asarray(values))
    result = dict(assisted=True, scene=seed, source=str(folder), cut=len(cmd), release_tick=release,
                  prefix_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(),
                  trial=index, steps=res['steps'], limit=steps, permit=permit, next_grip=close,
                  plausible_start=valid, scores=hits, early=permit is not None and (not valid or permit/50 < credit),
                  track_lost=p.seat.lost, sponge_method='bounded' if candidate else 'confirm',
                  descent=getattr(p.sponge, 'audit', []), hold_states=labels, lost='lost' in labels)
    result['sponge_evidence'] = evidence(result, dst)
    assert len(wrist_evidence) == len(labels)
    for reading, state in zip(wrist_evidence, labels):
        reading["state"] = state
    atomic(dst / 'wrist-evidence.json', json.dumps(wrist_evidence, indent=2))
    result['fresh_after_close'] = sum(x["fresh"] for x in wrist_evidence)
    result['sponge_after_close'] = close is not None and hits.get('4a_sponge_picked_up', -1.) > close / 50
    result['retained_candidate'] = bool(valid and not result['early'] and not result['lost']
            and result['sponge_after_close']
            and res['steps'] == steps and result['sponge_evidence'] == 'hold candidate'
            and len(labels) >= 6 and labels[-6:] == ['held']*6)
    atomic(dst/'summary.json', json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'hold_states'}), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        for i in range(8):
            folder, seed, release, cmd = source(i)
            assert np.array_equal(cmd, source(i ^ 1)[3])
            print(i, seed, release, folder, hashlib.sha256(cmd.tobytes()).hexdigest()[:12])
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or launch as a Slurm array')

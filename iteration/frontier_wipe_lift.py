"""ASSISTED paired lift and transit experiment, both using W12 fit 0.

Compare vertical clearance followed by W12 with the same clearance followed
by base-only transit. Replay is confined to the exact 92912 raised grip.
"""
import sys
import os
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from frontier_wipe import source, Transfer, ordered, ROOT


def pair(index):
    if index not in range(4):
        raise IndexError(index)
    # Keep the wipe fit, measured-grip gate and source identical within pairs.
    folder,s,spec,prefix = source(index - index%2)
    assert spec['seed'] == 0
    return folder,s,spec,prefix


class Travel:
    """Public feedback, with the rate and clearance already measured for W12."""
    def __init__(self, base_only):
        self.base_only = base_only
        self.phase = 'lift'
        self.count = 0
        self.depart = self.arrive = None
        self.trace = []

    def apply(self,tick,proposal,previous,gap,radius,rate,sample,original_load):
        if self.phase == 'local':
            return proposal
        # Intercept only transfer, leaving W12 floor approach and dwell intact.
        if self.phase == 'transit' and radius <= .105:
            self.arrive = tick
            self.phase = 'local'
            return proposal
        out = proposal.copy()
        supported = (sample['state']=='held' and sample['fresh'] and sample['aligned']
                     and abs(sample['angle']-original_load) < .085)
        if not supported:
            out[:] = previous
            out[:,16:] = 0.
            self.count = 0
            mode = 'pause'
        elif self.phase == 'lift':
            # No lateral recentering or base motion while establishing clearance.
            out[:] = previous
            out[:,16:] = 0.
            out[:,9] += np.clip(.18*gap,0.,rate)
            self.count = self.count+1 if gap <= .030 else 0
            if self.count >= 3:
                self.phase = 'transit'
                self.depart = tick+4
            mode = 'lift'
        else:
            # W12 slows the base if clearance falls. Never advance below it.
            if gap > .030:
                out[:] = previous
                out[:,16:] = 0.
                out[:,9] += np.clip(.18*gap,0.,rate)
                mode = 'restore'
            elif self.base_only:
                # Keep the arm stationary relative to the moving base. Near
                # the target W12 resumes its own wrist alignment and descent.
                out[:,7:14] = previous[7:14]
                mode = 'base'
            else:
                mode = 'w12'
        self.trace.append([tick,mode,float(gap),float(radius),float(sample['angle'])])
        return out


class LiftTransfer(Transfer):
    def __init__(self,wipe,base_only):
        super().__init__(wipe)
        self.travel = Travel(base_only)

    def predict(self,obs):
        w = self.wipe
        t = 4*len(w.cmd)
        proposal = super().predict(obs)
        if t < w.cut or w.failed is not None:
            return proposal
        a = w.anchor
        # The existing report records the W12 proposal. Feed the actual four
        # actions back to W12 before its next observation.
        tip,_ = a.pose(obs)
        out = self.travel.apply(t,proposal,w.cmd[-2][-1],a.high-tip[2],a.log[-1][3],
                                a.rate,self.gate.samples[-1],a.start_load)
        assert np.isfinite(out).all() and (out[:,15]<0).all()
        w.cmd[-1] = out.copy()
        return out


def trial(index):
    from wipe_trial import Wipe, Record, run, pending, atomic, W
    from wipe_anchor import Anchor
    from wipe_tilt import Pivot
    if not pending() or any((p/'STOP').exists() for p in (ROOT, ROOT.parent, W)):
        raise RuntimeError('Stopped or outside experiment window')
    folder,s,spec,prefix = pair(index)
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True,exist_ok=False)
    wipe = Wipe(spec['model'],prefix,s['next_grip'])
    assert wipe.cut == len(prefix)
    a = Anchor(spec['anchor'],spec['seed'],clearance=spec['clearance'],zone=spec['zone'])
    a.local_low = spec['local_low']
    a.pivot = Pivot(spec['zone'])
    a.dwell = spec['dwell']
    a.unload_enabled = spec['unload']
    a.min_samples = spec['min_samples']
    wipe.anchor = a
    live = LiftTransfer(wipe,bool(index%2))
    agent = Record(live)
    # Same budget for both arms of the pair. Allow 40 additional controller
    # updates so a slower vertical test does not steal the withdrawal window.
    limit = wipe.cut + spec['ticks'] + 160
    method = 'lift-base' if index%2 else 'lift-resume'
    print('ASSISTED',folder,method,'cut',wipe.cut,'limit',limit,flush=True)
    result = run(agent,dst/'run',4,limit,rate=50,local_scene_seed=s['scene'])
    agent.save(dst/'robot.npz',4)
    cmd = np.concatenate(wipe.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=cmd,proposal=np.asarray(wipe.log))
    np.save(dst/'anchor.npy',np.asarray(a.log))
    atomic(dst/'wrist-evidence.json',json.dumps(live.gate.samples,indent=2))
    atomic(dst/'travel.json',json.dumps(live.travel.trace,indent=2))
    # Score events are audit-only and only accessed after the rollout.
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    hits = {e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent = np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    assert np.array_equal(cmd[:wipe.cut],prefix)
    valid = bool(live.passed and wipe.armed and ordered(s,hits,wipe.cut))
    credited = [k for k,t in hits.items() if valid and k.startswith('4b_wipe_')
                and t >= wipe.cut/50+.5 and (wipe.failed is None or t<wipe.failed/50)]
    retained = bool(valid and wipe.failed is None and result['steps']==limit and live.gate.retained())
    summary = dict(assisted=True,trial=index,source=str(folder),scene=s['scene'],variant=method,
                   prefix_sha256=sha256(prefix.tobytes()).hexdigest(),config=spec,cut=wipe.cut,
                   next_grip=wipe.close,armed=wipe.armed,fresh_handoff=live.passed,valid=valid,
                   lost=wipe.failed,scores=hits,credited=credited,steps=result['steps'],limit=limit,
                   depart=live.travel.depart,arrive=live.travel.arrive,phase=live.travel.phase,
                   contact_index=getattr(a,'contact_index',None),withdraw_index=getattr(a,'withdraw',None),
                   retained_candidate=retained,floor_with_retention=retained and '4b_wipe_floor' in credited)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def check():
    from frontier_wipe_check import check as replay
    replay()
    rate = float(np.load('out/recheck/floor.npz')['rate'])
    for i in range(4):
        folder,s,spec,prefix = pair(i)
        assert np.array_equal(prefix,pair(i^1)[-1])
        mode = Travel(bool(i%2))
        prev = prefix[-1].copy()
        sample = dict(fresh=True,aligned=True,state='held',angle=1.18)
        proposal = np.tile(prev,(4,1))
        proposal[:,7] += .010
        proposal[:,16:] = .12
        for j,gap in enumerate([.10,.02,.02,.02]):
            out = mode.apply(4*j,proposal,prev,gap,.6,rate,sample,1.18)
            assert (out[:,16:]==0).all() and (out[:,7:9]==prev[7:9]).all()
            assert 0 <= out[0,9]-prev[9] <= rate+1e-6
            prev = out[-1].copy()
        assert mode.depart == 16
        stale = mode.apply(16,proposal,prev,.01,.5,rate,dict(sample,fresh=False),1.18)
        assert (stale[:,16:]==0).all() and (stale[:,7:14]==prev[7:14]).all()
        out = mode.apply(20,proposal,prev,.01,.5,rate,sample,1.18)
        assert (out[:,16:]==proposal[:,16:]).all()
        assert (out[:,7]==(prev[7] if i%2 else proposal[0,7])).all()
        assert np.array_equal(mode.apply(24,proposal,prev,.01,.10,rate,sample,1.18),proposal)
        assert mode.arrive == 24
        print(i,folder,'paired source, fresh clearance, stale veto, arm, base and handoff OK')


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or a Slurm array')

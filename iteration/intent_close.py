"""Assisted closure-only trial. Test a fitted top-down sweep against longer passive release.

The fixture replays opening only. There is no installed replacement part.
The live return uses the public joint history and gripper readings, never the meter.
"""
import json
import os
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from frontier_close import Return, tip, observed, bounded, validate, source, audit_return

ROOT = Path('out/recheck/intent-close')
OLD = Path('out/recheck/frontier-close/93169')
LIVE_STEPS = 1300


class Press(Return):
    def __init__(self,prefix,low):
        super().__init__(prefix,low,False)
        self.fit = json.loads((ROOT/'intent.json').read_text())
        self.plan = []
        self.advance = []
        self.stroke_at = self.contact_at = self.recovery = None
        self.finished = False

    def _begin(self,measured):
        super()._begin(measured)
        high = tip(measured[0])
        path = np.stack([tip(w) for w in self.history[self.low:]])
        floor_z = float(self.fit['contact'][2])
        # The lowest pose can precede the actual handle by several centimeters.
        # Locate the last low tip just before the achieved lift instead.
        low = path[path[:,2]<path[:,2].min()+.045][-1]
        assert .20 < high[2]-low[2] < .55
        rel = np.array(self.fit['relative'])
        # Map the side-facing demonstration frame onto our front-facing base.
        # A sweep toward demo -y becomes a sweep back toward the front (-x).
        delta = rel[:,[1,0,2]] * [1.,-1.,1.]
        goal = np.array([low[0]+.055, np.clip(high[1]-.115,.11,.21), floor_z])
        # Keep the approach within the demonstrated reach of this replay.
        x_top = min(high[0]+.025,goal[0]+delta[0,0])
        assert x_top>goal[0]+.05
        delta[:,0] *= (x_top-goal[0])/delta[0,0]
        delta[:,2] *= (high[2]-.025-goal[2])/delta[0,2]
        stroke = goal+delta
        peak = high[2]+.17
        orient = Rotation.from_quat(measured[0,3:])
        pitch = Rotation.from_rotvec([0.,-.20,0.])*orient
        def add(name,p,r):
            self.plan.append((name,np.r_[p+.21*r.as_matrix()[:,0],r.as_quat()]))
        # First clear the underside, then go over the front edge. The hand
        # never descends from the original position underneath the raised lid.
        add('clear', high+[-.21,0.,.005], orient)
        add('rise', [high[0]-.21,goal[1],peak], pitch)
        add('over', [x_top,goal[1],peak], pitch)
        for i,p in enumerate(stroke[:6]):
            add('press',p,pitch if i==0 else orient)
        for p in stroke[6:8]:
            add('release',p,orient)
        add('exit',[high[0]-.265,high[1],high[2]],orient)
        self.route=[(n,tip(w).tolist()) for n,w in self.plan]
        self.i = self.stuck = 0

    def retreat(self,t,p,reason):
        self.recovery = (t,reason)
        # Lift off briefly, then pull back horizontally at the current height.
        self.plan=self.plan[:self.i]
        p = p.copy()
        p[2] = min(p[2]+.08,tip(self.start[0])[2]+.14)
        self.plan.append(('release',p.copy()))
        p[0] = min(p[0],self.start[0,0]-.265)
        self.plan.append(('exit',p))
        self.stuck = 0

    def control(self,t,measured,grip):
        out = super().control(t,measured,grip)
        if self.phase in ('right','blocked','settle'):
            return out
        assert self.right_at is not None
        if t==self.right_at:
            self.phase = self.plan[0][0]
            return out
        w = measured[0]
        p = tip(w)
        prev = out[0,:7]
        lag = np.linalg.norm(prev[:3]-w[:3])
        name,goal = self.plan[self.i]
        self.phase = name
        moving = np.linalg.norm(self.motion[-1]-self.motion[-2])
        self.stuck = self.stuck+1 if lag>.025 and moving<.0025 else 0
        if name=='press' and self.stroke_at is None:
            self.stroke_at=t
        if name=='press' and self.stuck>=3 and self.contact_at is None:
            self.contact_at=t
        if self.stuck>=9 or t-self.right_at>760:
            if self.recovery is not None and self.stuck>=12:
                self.phase='blocked'
                return out
            if self.recovery is None:
                self.retreat(t,w,'tracking_lag' if self.stuck>=9 else 'time_limit')
                return out
        if lag<.045:
            out[:,:7] = bounded(prev,goal)
        if np.linalg.norm(out[0,:3]-goal[:3])<.001 and abs(out[0,3:7]@goal[3:])>.999 and lag<.04:
            self.advance.append([t,name,p.tolist()])
            if self.i==len(self.plan)-1:
                if self.log[-1][3]>.16:
                    self.clear_at=t
                    self.phase='settle'
                    self.finished=True
            else:
                self.i+=1
        return out


def build(index):
    folder,scene,low,prefix=source(index)
    m = Press(prefix,low) if index%2==0 else Return(prefix,low,False)
    return folder,scene,m


def trial(index):
    from heading_trace import Record
    from benchmark import run
    from confirm_watch import atomic
    from mv_schedule import pending
    from frontier_stage_audit import arm, report
    if not pending() or any((p/'STOP').exists() for p in (ROOT,ROOT.parent)):
        raise RuntimeError('Stopped or outside experiment window')
    folder,scene,m=build(index)
    cut=m.cut
    dst = ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    policy = Record(m)
    method = 'expert_press' if isinstance(m,Press) else 'long_outward'
    print('ASSISTED open-lid diagnostic',scene,method,'cut',cut,flush=True)
    arm(dst,cut)
    result=run(policy,dst/'run',4,cut+LIVE_STEPS,rate=50,local_scene_seed=scene)
    policy.save(dst/'robot.npz',4)
    issued=np.concatenate(m.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued)
    atomic(dst/'feedback.json',json.dumps(m.log,indent=2))
    physics=report(dst,cut,result['steps'])
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    scores={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==issued.shape and np.allclose(sent,issued,rtol=1e-5,atol=1e-5)
    validate(issued,m)
    rows=[json.loads(line) for line in (dst/'measurements.jsonl').read_text().splitlines()]
    audit=audit_return(issued,m,rows)
    verified=bool(physics['open_through_prior_second'] and physics['open_at_cut']
                  and scores.get('1b_lid_stable_open',1e6)<=cut/50)
    returned=bool(verified and audit['withdrawn_two_seconds'] and physics['returned_closed_one_second'])
    info={}
    if isinstance(m,Press):
        info=dict(stroke_at=m.stroke_at,stall_proxy_at=m.contact_at,recovery=m.recovery,
                  goal_route=m.route,measured_route=m.advance,train_used=m.fit['used'],
                  closed_after_stroke=bool(returned and m.stroke_at and audit['first_closed_still_at']>m.stroke_at))
    else:
        with np.load(OLD/str(index)/'trace.npz') as z:
            info=dict(matched_original=np.array_equal(issued[:cut+800],z['cmd']))
    prior=[json.loads((OLD/str(i)/'summary.json').read_text()) for i in (index//2*2,index//2*2+1)]
    summary=dict(trial=index,scene=scene,source=str(folder),method=method,assisted=True,
                 diagnostic_only=True,cut=cut,steps=result['steps'],physics=physics,
                 prior_closed_final_s={r['method']:r['physics']['closed_final_s'] for r in prior},
                 prefix_sha256=sha256(m.prefix.tobytes()).hexdigest(),scores=scores,
                 right_retracted_at=m.right_at,left_withdrawn_at=m.clear_at,last_phase=m.phase,
                 valid=verified,**audit,physical_return=returned,**info,
                 returned_after_left_motion=returned and audit['closure_timing']=='after_left_motion')
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def check():
    for index in range(4):
        folder,scene,m=build(index)
        cut=m.cut
        prior=OLD/str(index|1)
        with np.load(prior/'robot.npz') as z:
            poses=observed(z['q'])
            grips=z['g']
        with np.load(prior/'trace.npz') as z:
            prior_cmd=z['cmd']
        for prevent in (False,True):
            _,_,m=build(index)
            m.history=list(poses[:cut//4,0])
            m.cmd=list(m.prefix.reshape(-1,4,20))
            measured=poses[cut//4].copy()
            for t in range(cut,cut+LIVE_STEPS,4):
                if not prevent and (m.right_at is None or index%2==1) and t<len(prior_cmd):
                    measured=poses[t//4].copy()
                cmd=m.control(t,measured,grips[cut//4])
                m.cmd.append(cmd)
                if not prevent:
                    measured=cmd[-1,:14].reshape(2,7).astype(float)
            issued=np.concatenate(m.cmd)
            validate(issued,m)
            if prevent:
                assert m.phase=='blocked' and m.right_at is None
            else:
                assert m.phase=='settle' and m.clear_at+100<len(issued)
                if index%2:
                    assert np.allclose(issued[:len(prior_cmd)],prior_cmd,rtol=0,atol=1e-6)
                    print(index,scene,'prior control reproduced')
                else:
                    assert m.stroke_at and m.recovery is None
                    print(index,scene,'ideal stroke',m.stroke_at,m.clear_at,np.round(m.route[8][1],3))


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or a Slurm array')

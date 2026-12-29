"""Assisted floor release and body position test with observed arm compensation.

Use the same reach and pressure policy on both arms of each comparison. The
treatment additionally fits the right fingertip inside the train-only work
envelope by adjusting the base *before* descent. No score enters control.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from geometry import fk
from night_wipe import plan as baseline, read, fixture, evaluate, LIVE_STEPS
from night_wipe_policy import Lower
from night_wipe_roll import individual

OUT=Path('out/recheck/night-shift')
ENVELOPE='a609aba439ba0aa3167ab06174071009ee2ed31059a79ab0e32448c1b9e0ba90'
CAP=.145
SPEED=.075
SAMPLES=6


def plan():
    return [dict(baseline()[i],pair=i,adjust=adjust,samples=SAMPLES,speed_m_s=SPEED,
                 cap_m=CAP,envelope=ENVELOPE) for i in (4,0,2) for adjust in (False,True)]


def envelope():
    path=Path('out/recheck/envelope.npz')
    assert sha256(path.read_bytes()).hexdigest()==ENVELOPE
    with np.load(path) as z:
        d=z['arr_4']
        keep=((z['arr_1']==0)&(abs(d[:,0])<.30)&(abs(d[:,1])<.29)
              &(d[:,1]<-.10)&(np.linalg.norm(d[:,:2],axis=1)>.185))
        assert keep.sum()>=100
        return np.percentile(z['arr_5'][keep,:2],[10,25,75,90],axis=0)


def observed(p,r,q):
    # Both wrists independently recover world_from_base. Public TCP records
    # carry a local X half-turn relative to the link used by forward kinematics.
    w=fk(torch.as_tensor(q))[:,0].numpy()
    rot=Rotation.from_quat(np.asarray(r).reshape(-1,4)).as_matrix().reshape(len(q),2,3,3)
    frames=(rot*[1.,-1.,-1.])@w[:,:,:3,:3].swapaxes(-2,-1)
    roots=p-(frames@w[:,:,:3,3:])[:,:,:,0]
    tips=p-.21*rot[:,:,:,0]
    return roots,frames,tips


def bounded(v,r):
    return v*min(1.,r/max(1e-9,float(np.linalg.norm(v))))


def drive(v):
    x,y=v
    return np.array([x-y,x+y,x+y,x-y])


class Shift(Lower):
    def __init__(self,prefix,first,close,adjust):
        super().__init__(prefix,first,close,'direct')
        self.adjust=adjust
        self.bounds=envelope()
        self.speed=np.zeros(2)
        self.control=[]
        self.reference=None
        self.press=0
        self.body_end=None
        self.max_move=0.

    def begin(self,t,p,local,frame,obs):
        super().begin(t,p,local,frame,obs)
        self.start_root=self.root.copy()
        self.start_frame=frame.copy()
        self.last_root=self.root.copy()
        self.left_start=self.tips[0].copy()
        local_goal=(frame.T@(np.r_[self.column,p[2]]-self.root))[:2]
        lo,inner_lo,inner_hi,hi=self.bounds
        outside=np.linalg.norm(local_goal-np.clip(local_goal,lo,hi))>.003
        offset=bounded(local_goal-np.clip(local_goal,inner_lo,inner_hi),CAP)
        enabled=bool(self.adjust and outside and self.armed)
        self.reference=self.root+(frame@np.r_[offset,0.] if enabled else np.zeros(3))
        self.initial_local=local_goal
        self.offset_requested=float(np.linalg.norm(self.reference-self.root))
        self.stopped=0
        if enabled:
            self.phase='reposition'
        else:
            self.body_end=t
        print('Adjustment',enabled,'initial local goal',local_goal,'requested',self.offset_requested,flush=True)

    def reposition(self,t,p,local,frame,target,sample,fresh):
        step=float(np.linalg.norm(self.root-self.last_root))
        self.last_root=self.root.copy()
        self.last=p.copy()
        self.missing=0 if fresh else self.missing+1
        error=(frame.T@(self.reference-self.root))[:2]
        radius=np.linalg.norm(error)
        xy=self.column-p[:2]
        height=float(p[2]-self.floor)
        if self.missing>=4 or abs(sample['angle']-self.load)>.030:
            self.stop(t,'grip')
        elif (np.linalg.norm(local-target)>.102 or np.linalg.norm(xy)>.072 or height<.25 or
              abs(self.initial[2]-p[2])>.065 or np.linalg.norm(self.start_frame-frame)>.16):
            self.stop(t,'reposition tracking')
        elif (self.tips[0,2]<self.floor+.26 or self.tips[0,2]<self.left_start[2]-.045
              or np.linalg.norm(self.tips[0]-p)<.29):
            self.stop(t,'left clearance')
        elif t-self.cut>=352:
            self.stop(t,'reposition bound')
        if self.halt is not None or not fresh or not self.gate.retained():
            return target
        if radius>.009 and self.max_move<CAP-.004:
            self.speed=bounded(2.*error,SPEED)*np.clip((.060-np.linalg.norm(xy))/.030,0.,1.)
        self.stopped=self.stopped+1 if (radius<.013 and step<.002 and
                            np.linalg.norm(xy)<.025 and not self.speed.any()) else 0
        if self.stopped>=5:
            self.phase='center'
            self.body_end=t
            self.good=0
            return target
        # Move the arm opposite the predicted base travel, then correct the
        # remaining observed tip error without integrating estimated odometry.
        delta=frame.T@np.r_[.18*xy,.13*(self.initial[2]-p[2])]
        delta[:2]-=self.speed*(4./50)
        return target+np.clip(delta,-self.rate,self.rate)

    def advance(self,t,p,local,frame,target,sample):
        self.speed[:]=0.
        lag=frame@(local-target)
        load=sample['angle']-self.load
        fresh=bool(sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665)
        self.max_move=max(self.max_move,float(np.linalg.norm(self.root-self.start_root)))
        if sample['state']=='lost' and self.lost is None:
            self.lost=t
        if self.lost is not None:
            self.stop(t,'grip')
        elif (self.disagreement>.006 or self.frame_error>.015 or np.linalg.norm(frame-self.frame)>.003
              or not np.isfinite(np.r_[frame.ravel(),self.root,p,local,load]).all()):
            self.stop(t,'pose disagreement')
        elif self.max_move>CAP+.012:
            self.stop(t,'body displacement')
        if self.halt is not None:
            return target
        if self.phase=='reposition':
            return self.reposition(t,p,local,frame,target,sample,fresh)
        if self.phase=='seat':
            consistent=bool(fresh and lag[2]>self.rate and abs(load)<.085 and abs(p[2]-self.floor)<.12)
            self.press=self.press+1 if consistent else 0
            if self.press>=SAMPLES:
                self.phase='lift'
                self.lift=t
        result=super().advance(t,p,local,frame,target,sample)
        if self.touch==t:
            self.press=int(fresh and lag[2]>self.rate and abs(load)<.085)
        return result

    def predict(self,obs):
        t=4*len(self.cmd)
        if t<self.cut:
            return super().predict(obs)
        b,r,p=observed(obs['eef_pos'][None],obs['eef_quat'][None],obs['joint_pos'][None])
        self.disagreement=float(np.linalg.norm(b[0,0]-b[0,1]))
        self.frame_error=float(np.linalg.norm(r[0,0]-r[0,1]))
        self.frame=r[0,1]
        self.root=b[0].mean(0)
        self.tips=p[0]
        out=super().predict(obs)
        if self.speed.any():
            assert self.phase=='reposition' and self.gate.retained() and self.halt is None
            out[:,16:]=drive(self.speed)
            self.cmd[-1]=out.copy()
        err=np.linalg.norm((self.reference-self.root)[:2])
        goal=(self.frame.T@(np.r_[self.column,self.tips[1,2]]-self.root))[:2]
        self.control.append(dict(tick=t,phase=self.phase,body=self.root.tolist(),speed=self.speed.tolist(),
            moved=float(np.linalg.norm(self.root-self.start_root)),remaining=float(err),
            local_goal=goal.tolist(),tip_z=float(self.tips[1,2]),left_z=float(self.tips[0,2]),
            offset=float(self.gate.samples[-1]['angle']-self.load),samples=self.press,
            z_lag=float((self.frame@self.log[-1][3])[2]),disagreement=self.disagreement))
        return out


def verify(w,cmd):
    assert np.array_equal(cmd[:w.cut],w.prefix) and np.isfinite(cmd).all()
    assert (cmd[w.cut:,15]<0).all()
    assert (cmd[w.cut:,:7]==cmd[w.cut-1,:7]).all() and (cmd[w.cut:,10:16]==cmd[w.cut-1,10:16]).all()
    assert np.max(np.abs(np.diff(cmd[w.cut-1:,7:10],axis=0)))<=w.rate+1e-6
    for row in w.control:
        t=row['tick']
        speed=np.asarray(row['speed'])
        assert np.linalg.norm(speed)<=SPEED+1.e-7
        assert np.allclose(cmd[t:t+4,16:],drive(speed),rtol=0,atol=1.e-7)
        if speed.any():
            assert row['phase']=='reposition' and w.adjust and row['moved']<CAP
            assert row['tip_z']>w.floor+.25 and abs(row['offset'])<=.030
    if w.halt is not None:
        assert (cmd[w.halt:,7:14]==cmd[w.halt-1,7:14]).all() and (cmd[w.halt:,16:]==0).all()
    if w.down is not None:
        assert (cmd[w.down:,16:]==0).all()


def pressure(w,metrics):
    state={r['tick']:r for r in w.control}
    samples={r['tick']:r for r in w.gate.samples}
    def measure(a,b):
        if a is None or b is None:
            return None
        data=[state[t] for t in range(a,b+1,4) if t in state]
        if not data:
            return None
        support=sum(1 for r in data if (s:=samples[r['tick']])['fresh'] and s['aligned']
                    and .85<s['angle']<1.665)
        return dict(start=a,end=b,count=len(data),aligned_loaded=support,
             peak_z_lag_mm=max(z['z_lag'] for z in data)*1000,
             jaw_range_mrad=[min(z['offset'] for z in data)*1000,max(z['offset'] for z in data)*1000],
             vertical_rise_mm=1000*(data[-1]['tip_z']-data[0]['tip_z']))
    event_windows={}
    for name,value in metrics['scores'].items():
        if name.startswith('4b_wipe_'):
            tick=round(value*50)//4*4
            event_windows[name]=measure(tick-24,tick+24)
    return dict(events=event_windows,seat=measure(w.touch,w.lift),lift=measure(w.lift,w.clear))


def trial(index):
    from night_start import allowed
    if not __debug__ or not allowed(OUT):
        raise RuntimeError('Outside experiment window')
    from benchmark import run
    from heading_trace import Record
    from confirm_watch import atomic
    assert 0<=index<len(plan()) and read(OUT/'plan.json')==plan()
    spec=plan()[index]
    folder,r,s,prefix,first=fixture(baseline()[spec['pair']])
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w=Shift(prefix,first,s['next_grip'],spec['adjust'])
    model=Record(w)
    limit=w.cut+LIVE_STEPS
    print('ASSISTED only',spec,w.cut,limit,flush=True)
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    model.save(dst/'robot.npz',4)
    cmd=np.concatenate(w.cmd)[:steps]
    np.savez(dst/'trace.npz',cmd=cmd)
    for name,rows in [('wrist-evidence',w.gate.samples),('entry',w.log),('orientation',w.attitude),
                      ('adjustment',w.control)]:
        atomic(dst/(name+'.json'),json.dumps(rows))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1.e-5)
    verify(w,cmd)
    metrics=evaluate(w,s,events,steps)
    held=individual(w,metrics,steps)
    summary=dict(assisted=True,trial=index,**spec,source=str(folder),cut=w.cut,steps=steps,limit=limit,
                 prefix_sha256=sha256(prefix.tobytes()).hexdigest(),next_grip=s['next_grip'],
                 armed=w.armed,fresh_handoff=w.armed,begin_descent=w.down,contact=w.touch,
                 lift=w.lift,cleared_at=w.clear,wall_start=w.wall,wall_proxy=w.wall_touch,
                 lost=w.lost,halt=w.halt,reason=w.reason,phase=w.phase,body_end=w.body_end,
                 initial_local_goal=w.initial_local.tolist(),body_request_m=w.offset_requested,
                 max_displacement_m=w.max_move,individual_held=held,
                 pressure=pressure(w,metrics),**metrics)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        from confirm_watch import atomic
        OUT.mkdir(parents=True,exist_ok=True)
        if not (OUT/'job.id').exists():
            atomic(OUT/'plan.json',json.dumps(plan(),indent=2))
        assert read(OUT/'plan.json')==plan()
        print(json.dumps(plan(),indent=2))
    elif sys.argv[1:]==['--check']:
        from night_wipe_shift_check import check
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --plan, --check or a Slurm array')

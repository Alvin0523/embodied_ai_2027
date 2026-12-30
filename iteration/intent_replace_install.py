"""Assisted transport after a demonstrated-style replacement pickup.

Replay the exact pre-wipe assisted pickup up to a sustained measured hold.
Online motion uses wrist camera, joint and EEF feedback. The independent
stage audit runs after completion and cannot promote missing wipe points.
"""
from pathlib import Path
import os
import json
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from frontier_replace import measured,turn
from intent_replace import Proposal, CAM

OUT=Path('out/recheck/intent-install')
SRC=OUT.parent/'frontier-retry/93207/0'
LIMIT=1320


def source():
    r=json.loads((SRC/'summary.json').read_text())
    assert r['measured_hold'] and r['scene']==1217 and r['close']==2968
    cut=r['close']+160
    with np.load(SRC/'trace.npz') as z:
        a=z['cmd'][:cut].astype('f')
    closed=a[:,15]<0
    edges=np.flatnonzero(closed & ~np.r_[False,closed[:-1]])
    assert edges.tolist()==[1948,r['close']] and closed[edges[-1]:].all()
    assert (a[edges[-1]:,14]>0).all() and (a[edges[-1]:,16:]==0.).all()
    return r,a,tuple(map(int,edges))


def clamped(v,cap):
    return v*min(1.,cap/(np.linalg.norm(v)+1e-9))


def sensor(obs):
    hand,base,_=measured(obs)
    tip=np.asarray(obs['eef_pos'][1])-base@(.21*hand[:3,0])
    return tip,base,float(obs['gripper_pos'][1])


def rot(a):
    return Rot.from_quat(a[10:14]).as_matrix()


class Install:
    def __init__(self,index,prefix,edges):
        assert index in (0,1)
        self.index=index
        self.prefix=prefix
        self.first,self.close=edges
        self.t=0
        self.p=json.loads((OUT/'profile.json').read_text())
        self.model=Proposal()
        self.cmd=[]
        self.log=[]
        self.visual=[]
        self.held=0
        self.peak=-np.inf
        self.stage='raise'
        self.failure=None
        self.release=None
        self.votes=0
        self.prevtip=None
        self.arrival=None
        self.turn=Rot.from_rotvec(self.p['tilt']).as_matrix() if index else np.eye(3)
        self.orientation=rot(prefix[-1])
        with np.load('out/finish/rim-drive.npz') as data:
            self.drive=data['gain']
        with np.load('out/recheck/models/anchor-onpolicy-0.npz') as data:
            self.cap=data['cap']

    def capture(self,obs):
        t=self.t
        if t==self.first:
            self.old=sensor(obs)[0].copy()
        if self.close-8<=t<=self.close:
            self.visual.append(self.model(obs,'replacement'))
        if self.close<=t<len(self.prefix):
            tip,_,g=sensor(obs)
            if t==self.close:
                self.start=tip.copy()
            loaded=1.<g<1.665 and tip[2]-self.start[2]>=.08
            self.held=self.held+1 if loaded else 0

    def move(self,tip,base,grip):
        p=self.p
        out=self.cmd[-1][-1].copy()
        out[16:]=0.
        if self.t==len(self.prefix):
            if self.held<6 or sum(v['visual_class']=='replacement' for v in self.visual)<2:
                self.failure='unconfirmed pickup replay'
        if self.release is None and not (1.<grip<1.665):
            self.failure=self.failure or 'lost measured load'
        if self.failure:
            return out
        self.peak=max(self.peak,float(tip[2]))
        d=base.T@(self.old-tip)
        radius=float(np.linalg.norm(d[:2]))
        speed=np.inf if self.prevtip is None else np.linalg.norm(tip-self.prevtip)
        self.prevtip=tip.copy()
        rise=tip[2]-self.start[2]
        high=self.start[2]+p['rise']
        target=self.old[2]+p['above']
        # First translate vertically. Rotate about the fingertip during rise.
        # Do not move across the rim until the measured lift clears the
        # fifth percentile of demonstrated transport heights.
        if self.stage=='raise' and rise>=p['min_rise']:
            self.stage='carry'
        if self.stage=='carry' and radius<=.05 and rise>=p['min_rise']:
            self.stage='lower'
            self.arrival=self.t
        if self.stage=='lower' and radius>.10:
            self.stage='raise'
            self.votes=0
        if self.stage=='lower':
            # Inside half the 5 cm placement radius leaves room for object offset.
            near=(radius<=.025 and p['min_above']<=-d[2]<=p['max_above']
                  and abs(target-tip[2])<=p['lower_step'] and speed<=p['max_step']
                  and self.peak-tip[2]>=p['min_fall'])
            self.votes=self.votes+1 if near else 0
            if self.votes>=3:
                self.release=self.t
                self.stage='open'
                self.final=out[7:10].copy()
        if self.stage=='open' and abs(grip)<.45:
            self.stage='retreat'
        if self.stage in ('open','retreat'):
            out[15]=1.
            if self.stage=='retreat':
                goal=self.final.copy()
                goal[2]+=.15
                out[7:10]+=clamped(goal-out[7:10],p['lift_step'])
        else:
            current=rot(out)
            cmdtip=out[7:10]-.21*current[:,0]
            lowering=self.stage=='lower'
            desired=self.orientation if lowering else self.turn@self.orientation
            out[10:14]=turn(out[10:14],desired,p['spin'])
            following=rot(out)
            height=target if lowering else high
            # Close most of the XY gap using the base, then center the wrist
            # using the moving-frame measurement before opening the jaws.
            if self.stage=='carry' and rise>=p['min_rise']:
                u,v=np.clip(self.drive*d[:2],-self.cap,self.cap)
                out[16:]=[u-v,u+v,u+v,u-v]
            if lowering:
                cmdtip[:2]+=clamped(.22*d[:2],p['lower_step'])
            dz=height-tip[2]
            cmdtip[2]+=np.clip(.22*dz,-p['lower_step'],p['lift_step'])
            goal=cmdtip+.21*following[:,0]
            out[7:10]+=clamped(goal-out[7:10],.045)
        self.log.append(dict(tick=self.t,stage=self.stage,tip=tip.tolist(),
                             d=d.tolist(),grip=grip,xy=radius,votes=self.votes,
                             rise=float(rise),high=float(high),release_z=float(target)))
        return out

    def predict(self,obs):
        t=self.t
        if t<len(self.prefix):
            self.capture(obs)
            a=self.prefix[t:t+4].copy()
        else:
            a=np.tile(self.move(*sensor(obs)),(4,1))
            assert a[0,14]>0 and (a[0,15]>0)==(self.release is not None)
            assert self.stage=='carry' or np.all(a[0,16:]==0.)
            assert np.linalg.norm(a[0,7:10]-self.cmd[-1][-1,7:10])<.05
        assert a.shape==(4,20) and np.isfinite(a).all()
        self.cmd.append(a)
        self.t+=4
        return a


def run(index):
    from benchmark import run as benchmark_run
    from frontier_stage_audit import arm,report
    from mv_schedule import pending
    assert pending() and not any((p/'STOP').exists() for p in (OUT,OUT.parent))
    r,a,edges=source()
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    policy=Install(index,a,edges)
    cut=len(a)
    # The meter must start BEFORE pickup for an independent new lift check.
    arm(dst,policy.close)
    result=benchmark_run(policy,dst/'run',4,cut+LIMIT,rate=50,local_scene_seed=r['scene'])
    steps=result['steps']
    physics=report(dst,policy.close,steps)
    events=[json.loads(s) for s in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.concatenate(policy.cmd)
    actual=np.asarray([e['values'] for e in events if e['type']=='action'])
    assert np.allclose(sent,actual,atol=1e-5,rtol=1e-5) and np.array_equal(sent[:cut],a)
    packed=any(e['type']=='score_point' and e['point']=='3_part_in_box_stable'
               and e['sim_time_s']<policy.close/50 for e in events)
    lift=physics['new_lift_at']
    valid=bool(packed and lift and policy.close<lift<=cut and policy.held>=6)
    place=bool(valid and policy.release and not policy.failure and physics['settled_after_lift']
               and steps-policy.release>=51 and policy.stage=='retreat')
    tag=dict(assisted=True,diagnostic_only=True,pre_wipe=True,source=str(SRC),scene=r['scene'],
             cut=cut,meter_start=policy.close,steps=steps,index=index,expert_tilt=bool(index),
             valid_prefix=valid,visual=policy.visual,hold_count=policy.held,failure=policy.failure,
             arrival=policy.arrival,release=policy.release,physical_placement=place,
             physics=physics,note='Assisted transport before wiping. No official replacement credit.')
    np.savez_compressed(dst/'trace.npz',cmd=sent)
    (dst/'control.json').write_text(json.dumps(policy.log,allow_nan=False))
    (dst/'summary.json').write_text(json.dumps(tag,indent=2,allow_nan=False)+'\n')
    print(tag,flush=True)


if __name__=='__main__':
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))

"""Assisted replacement reach from an open-handed, previously packed preview.

No wiping is simulated in this diagnostic. It cannot claim task points.
Replay stops two seconds after the stored release. Subsequent actions respond
only to the head camera, current public robot readings, and the past command.
"""
import json
import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from frontier_replace_fit import tray, OUT
from tray_geometry import arms, transform

HEAD='first_person_camera_rgb'
CASES=((60,5),(62,1))
# Median pose, approach workspace, drive and grip at the inferred close from
# frontier_replace_fit.calibrate(). Use wrist geometry for the XY fingertip
# offset because the camera view is typically occluded by the time of contact.
FORM=Rot.from_quat([-.5091136363,.5885819717,-.4210023062,-.4659738470]).as_matrix()
Z=1.029272676
BIAS=np.array([.007812315,.003236529,-.008293543])
WORK=np.array([.476898963,-.123682761])
LIFT=.5027001202


def select(index):
    c,k=CASES[index]
    src=next(Path(f'out/approach-study/confirm/guardedC{c}').glob(f'{k}-*/summary.json'))
    r=json.loads(src.read_text())
    t=r['release_tick']
    cut=t+100
    assert t%4==0 and not r['premature'] and not r['grip_lost']
    assert t/50<=r['scores']['3_part_in_box_stable']<cut/50
    assert r['sponge_permit'] is None or r['sponge_permit']>=cut
    with np.load(src.parent/'trace.npz') as z:
        prefix=z['cmd'][:cut].astype('f')
    assert prefix.shape==(cut,20) and np.isfinite(prefix).all()
    assert (prefix[t:,15]>0).all() and (prefix[-20:,14:16]>0).all()
    return src.parent,r,prefix


def yawrot(theta):
    return Rot.from_rotvec([0.,0.,theta]).as_matrix()


def turn(a,b,limit=.095):
    current=Rot.from_quat(a)
    delta=(Rot.from_matrix(b)*current.inv()).as_rotvec()
    delta*=min(1.,limit/(np.linalg.norm(delta)+1e-12))
    new=(Rot.from_rotvec(delta)*current).as_quat()
    return new if new@a>=0 else -new


def measured(obs):
    local=transform(obs['joint_pos'],arms[1])
    world=Rot.from_quat(obs['eef_quat'][1]).as_matrix()
    base=(world*[1.,-1.,-1.])@local[:3,:3].T
    origin=np.asarray(obs['eef_pos'][1])-base@local[:3,3]
    return local,base,origin


class Probe:
    def __init__(self,prefix):
        self.prefix=prefix
        self.t=0
        self.lock=deque(maxlen=5)
        self.goal=None
        self.cmd=[]
        self.log=[]
        self.votes=0
        self.close=None
        self.loaded=0
        self.raised=0
        self.failed=None
        self.nearest=None
        self.best_xy=None
        self.initial=None
        self.last_score=0.
        self.t0=None
        with np.load('out/finish/marker.npz') as z:
            self.gain=z['gain']
            self.limit=z['limit']
        with np.load('out/finish/rim-drive.npz') as z:
            self.drive=z['gain']

    def observe(self,obs):
        detection=tray(obs[HEAD],obs['joint_pos'])
        if detection is None or np.max(np.abs(obs['gripper_pos']))>.45:
            self.lock.clear()
            return
        xy,yaw,self.last_score=detection
        # The replacement begins to the robot's left, unlike the item just packed.
        if self.last_score<.54 or not (.18<xy[0]<.8 and .12<xy[1]<.75):
            self.lock.clear()
            return
        hand,base,origin=measured(obs)
        point=origin+base@np.r_[xy,.79]
        axis=base@yawrot(yaw)[:,0]
        self.lock.append((point,axis))
        if len(self.lock)==self.lock.maxlen:
            points,axes=map(np.stack,zip(*self.lock))
            goal=np.median(points,axis=0)
            if np.max(np.linalg.norm(points-goal,axis=1))<.025 and np.max(np.std(axes,axis=0))<.05:
                self.goal=goal
                self.axis=np.median(axes,axis=0)
                self.initial=xy.tolist()
                self.t0=self.t

    def live(self,obs):
        t=self.t
        out=self.cmd[-1][-1].copy()
        out[16:]=0.
        if self.failed or self.goal is None:
            self.raised=0
            return out
        hand,base,origin=measured(obs)
        local=base.T@(self.goal-origin)
        axis=base.T@self.axis
        rot=yawrot(np.arctan2(axis[1],axis[0]))
        target_rotation=rot@FORM
        goal=np.r_[local[:2]+.21*target_rotation[:2,0],Z]
        diff=hand[:3,3]-goal
        angular=float(Rot.from_matrix(target_rotation@hand[:3,:3].T).magnitude())
        xy=float(np.linalg.norm(diff[:2]))
        grip=float(obs['gripper_pos'][1])
        tip=hand[:3,3]-.21*hand[:3,0]
        dxy=float(np.linalg.norm(tip[:2]-local[:2]))
        self.best_xy=dxy if self.best_xy is None else min(self.best_xy,dxy)
        self.nearest=float(np.linalg.norm(diff)) if self.nearest is None else min(self.nearest,float(np.linalg.norm(diff)))
        drive=np.zeros(2)
        # Move the base toward the median demonstration workspace with the hand
        # raised. Brake for final approach, then rely on measured wrist error.
        raised=Z+min(.18,LIFT*.3)
        if self.close is None:
            phase='clear'
            dest=goal+rot@BIAS
            residual=local[:2]-WORK
            base_error=float(np.linalg.norm(residual))
            if base_error>.026 and hand[2,3]>raised-.05:
                drive=np.clip(self.drive*residual,-.2,.2)
                phase='align'
            arrived=base_error<=.026
            if not arrived or dxy>.048 or angular>.25:
                dest[2]=raised
                if not arrived:
                    dest[:2]=np.clip(dest[:2],[.27,-.40],[.57,-.08])
            else:
                phase='descend'
            ready=(arrived and dxy<.028 and xy<.033 and abs(diff[2])<.020 and angular<.20 and abs(grip)<.45)
            self.votes=self.votes+1 if ready else 0
            if self.votes>=3:
                self.close=t
                self.at_close=out.copy()
                self.base_height=float(hand[2,3])
                self.loaded=0
                phase='close'
                out[15]=-1.
                dest=out[7:10].copy()
            else:
                out[10:14]=turn(out[10:14],target_rotation)
        else:
            phase='wait'
            out[15]=-1.
            dest=self.at_close[7:10].copy()
            good=1.<grip<1.665
            self.loaded=self.loaded+1 if good else 0
            high=hand[2,3]-self.base_height>=.08
            self.raised=self.raised+1 if good and high else 0
            if self.loaded>=4:
                phase='lift'
                dest[2]+=min(.18,LIFT*.3)
            elif t-self.close>=60:
                self.failed='no measured load or load lost'
                dest=out[7:10].copy()
        out[7:10]+=np.clip(self.gain*(dest-out[7:10]),-self.limit,self.limit)
        vx,vy=drive
        out[16:]=[vx-vy,vx+vy,vx+vy,vx-vy]
        self.log.append(dict(tick=t,phase=phase,xy=dxy,z_error=float(diff[2]),angle=angular,
                             tray=local.tolist(),grip=grip,velocity=drive.tolist()))
        return out

    def predict(self,obs):
        t=self.t
        cut=len(self.prefix)
        if t>=cut-16 and self.goal is None:
            self.observe(obs)
        if t<cut:
            out=self.prefix[t:t+4].copy()
        else:
            row=self.live(obs)
            out=np.tile(row,(4,1))
            assert np.all(out[:,14]>0) and ((row[15]<0)==(self.close is not None))
            assert np.linalg.norm(row[7:10]-self.cmd[-1][-1,7:10])<.055
            assert self.close is None or np.max(abs(row[16:]))==0
        assert out.shape==(4,20) and np.isfinite(out).all()
        self.cmd.append(out)
        self.t+=4
        return out


def preflight(index):
    folder,r,prefix=select(index)
    m=Probe(prefix)
    cut=len(prefix)
    with np.load(folder/'robot.npz') as z:
        q,p,rot,g=[z[k] for k in ('q','p','r','g')]
    cap=cv2.VideoCapture(str(next(folder.rglob(HEAD+'.mp4'))))
    cap.set(1,cut-16)
    for t in range(0,cut+8,4):
        obs={}
        if t>=cut-16:
            j=t//4
            ok,image=cap.read()
            assert ok
            for _ in range(3):
                cap.grab()
            obs=dict(joint_pos=q[j],eef_pos=p[j],eef_quat=rot[j],gripper_pos=g[j])
            obs[HEAD]=image[:,:,::-1].copy()
        a=m.predict(obs)
        if t<cut:
            assert np.array_equal(a,prefix[t:t+4])
    cap.release()
    assert m.close is None and m.goal is not None and len(m.log)>0,(m.last_score,m.lock)
    print('Verified assisted handoff',index,CASES[index],r['scene_seed'],cut,m.initial,m.log[-1])


def run(index):
    from benchmark import run as benchmark_run
    from frontier_stage_audit import arm,report
    from mv_schedule import pending
    folder,r,prefix=select(index)
    cut=len(prefix)
    assert pending() and not any((p/'STOP').exists() for p in (OUT,OUT.parent))
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    policy=Probe(prefix)
    arm(dst,cut)
    result=benchmark_run(policy,dst/'run',4,cut+1100,rate=50,local_scene_seed=int(r['scene_seed']))
    physics=report(dst,cut,result['steps'])
    sent=np.concatenate(policy.cmd)
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    actual=np.asarray([v['values'] for v in events if v.get('type')=='action'])
    assert np.allclose(sent,actual,rtol=1e-5,atol=1e-5)
    assert np.array_equal(sent[:cut],prefix)
    labels={v['point']:v['sim_time_s'] for v in events if v.get('type')=='score_point'}
    valid=r['release_tick']/50<=labels.get('3_part_in_box_stable',-1)<cut/50
    new_lift=physics['new_lift_at']
    measured_hold=bool(valid and policy.close is not None and new_lift is not None
                       and policy.close<new_lift<=result['steps']
                       and policy.raised>=6 and policy.loaded>=6 and not policy.failed)
    np.savez_compressed(dst/'trace.npz',cmd=sent)
    (dst/'control.json').write_text(json.dumps(policy.log,allow_nan=False))
    summary=dict(source=str(folder),scene=int(r['scene_seed']),assisted=True,cut=cut,steps=result['steps'],
                 physics=physics,valid_prefix=valid,lock_tick=policy.t0,initial_tray=policy.initial,
                 min_tip_xy_m=policy.best_xy,min_wrist_error_m=policy.nearest,
                 close=policy.close,raised_samples=policy.raised,measured_hold=measured_hold,
                 failure=policy.failed,diagnostic_only=True,pre_wipe=True,
                 note='Partial local handoff before wiping. No official replacement points can be earned.')
    (dst/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    if '--check' in sys.argv:
        for index in range(len(CASES)):
            preflight(index)
    else:
        run(int(os.environ['SLURM_ARRAY_TASK_ID']))

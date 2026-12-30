"""Assisted pre-close intervention. Recenter an oblique grip before transport.

Retain the earlier aligned replay when the wrist is already inside the expert
angular envelope. For a mismatch, stop replay at the open hand and rotate
about the measured pad center before any finger closure. Use unchanged W12
after a fresh elevated load. No simulator state or score is a control input.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from frontier_wipe import source, Transfer, ordered, CAMS, read
from phase_advance import aligned, green
from sponge_follow import detect, transform, arms
from sponge_wrist_axis import axis, wrap
from intent_wipe_fit import D

MAX_TICKS = 128
UP_TICKS = 124
MAX_XYZ = .009
MAX_RAD = .045


def wrist(q):
    return transform(q,arms[1])


class PivotGrip:
    def __init__(self,close,deep):
        self.start = close
        self.close = self.abort = None
        self.deep = deep
        self.correct = False
        self.samples = []
        self.report = []
        self.previous = None
        self.count = self.missing = 0
        fit = read(D/'fit.json')
        self.mean = fit['angle_rad']
        self.tol = fit['bounds_rad'][2]
        self.fitted_z = fit['height'][1]
        with np.load('out/finish/sponge-contact.npz') as z:
            self.offset,self.level = z['offset'],float(z['z'])
        with np.load('out/finish/sponge-motion.npz') as z:
            self.screen,self.lift = z['screen'],z['lift']
        with np.load('out/finish/marker.npz') as z:
            self.gain,self.limit = z['gain'],z['limit']

    def sense(self,t,obs):
        q = obs['joint_pos']
        pose = wrist(q)
        xyz = pose[:3,3]+pose[:3,:3]@self.offset
        image = obs[CAMS[2]]
        fresh = self.previous is not None and not np.array_equal(image,self.previous)
        self.previous = image.copy()
        item = axis(image) if fresh else None
        blob = green(image) if item is not None else None
        err = float(wrap(item[0]-self.mean)) if item is not None else None
        if t<=self.start:
            head = detect(obs[CAMS[0]],q,xyz[:2])
            if head is not None and np.linalg.norm(head[0]-xyz[:2])<.04:
                self.samples.append(head[0].copy())
        return pose,xyz,blob,err

    def set_goal(self,pose,xyz,err):
        if len(self.samples)<2:
            self.abort='no head consensus'
            return
        center = np.median(self.samples,axis=0)
        if np.linalg.norm(center-xyz[:2])>.035 or np.linalg.norm(self.samples-center,axis=1).max()>.022:
            self.abort='inconsistent center'
            return
        self.center = center
        # The pivot is relative to measured FK. Account for the changing
        # wrist-to-tip offset so yaw adjustment does not drag the open hand.
        self.turn = float(np.clip(.80*err,-.53,.53))
        rot = Rotation.from_rotvec([0.,0.,self.turn]).as_matrix()@pose[:3,:3]
        self.goal_rot = Rotation.from_matrix(rot)
        self.goal = np.r_[center,xyz[2]]-rot@self.offset
        # Same yaw and XY, different contact depth. Neither goes below the
        # median height of the training wrists or descends more than 20 mm.
        self.goal[2] = min(pose[2,3],max(self.fitted_z,pose[2,3]-(.020 if self.deep else .005)))
        if not (.89<self.goal[2]<1.03 and np.linalg.norm(self.goal-pose[:3,3])<.14):
            self.abort='outside reach'

    def advance(self,t,prev,pose,xyz,blob,err,grip):
        out = prev.copy()
        out[15] = 1.
        out[16:] = 0.
        if self.abort:
            return out
        if t-self.start>=MAX_TICKS or grip>.45 or not np.isfinite(pose).all():
            self.abort='timeout or unexpected hand state'
            return out
        ok = bool(blob is not None and blob[2]>320 and err is not None)
        self.missing=0 if ok else self.missing+1
        if not ok:
            self.count=0
            if self.missing>=4:
                self.abort='wrist unavailable'
            return out
        gap = float(np.linalg.norm(xyz[:2]-self.center))
        lag = float(np.linalg.norm(prev[7:10]-pose[:3,3]))
        if gap>.052 or lag>.050:
            self.abort='tracking drift'
            return out
        measured = Rotation.from_matrix(pose[:3,:3])
        angle = float((measured.inv()*self.goal_rot).magnitude())
        self.report.append(dict(tick=t,axis_error_deg=float(np.degrees(err)),x_y_error_m=gap,
                                wrist_z=float(pose[2,3]),goal_angle_rad=angle,wrist=blob.tolist()))
        reached = bool(abs(err)<self.tol and aligned(blob,self.screen) and
                       angle<.06 and gap<.024 and abs(xyz[2]-self.level)<.04 and
                       abs(pose[2,3]-self.goal[2])<.007 and lag<.018)
        self.count = self.count+1 if reached else 0
        if self.count>=2:
            self.close=t
            self.approach=prev[7:10].copy()
            out[15]=-1.
            return out
        if lag>.028:
            return out
        prior = Rotation.from_quat(prev[10:14])
        delta = (prior.inv()*self.goal_rot).as_rotvec()
        shift = self.goal-prev[7:10]
        # Keep the pivot off the table until the wrist is mostly square.
        if angle>.12:
            shift[2]=0.
        f=min(1.,MAX_RAD/max(1e-6,np.linalg.norm(delta)),MAX_XYZ/max(1e-6,np.linalg.norm(shift)))
        out[7:10]+=f*shift
        out[10:14]=(prior*Rotation.from_rotvec(f*delta)).as_quat()
        return out

    def live(self,t,prev,obs):
        grip=float(obs['gripper_pos'][1])
        if self.abort:
            return prev.copy()
        if self.close is None:
            pose,xyz,blob,err = self.sense(t,obs)
            if t<self.start:
                return None
            if t==self.start:
                if err is None or not aligned(blob,self.screen) or grip>.45:
                    self.abort='unconfirmed preclose'
                elif abs(err)<=self.tol:
                    self.close=t
                    return None
                else:
                    self.correct=True
                    self.set_goal(pose,xyz,err)
            return self.advance(t,prev,pose,xyz,blob,err,grip)
        if not self.correct or t>=self.close+UP_TICKS:
            return None
        # Live lift with the expert motion estimate used by the original
        # sponge policy. No motion before measured finger closure.
        out=prev.copy()
        if grip>1.0 and t-self.close<120:
            out[7:10]+=np.clip(self.gain*(self.approach+self.lift-out[7:10]),-self.limit,self.limit)
        return out


class AdjustedTransfer(Transfer):
    def __init__(self,wipe,deep):
        super().__init__(wipe)
        self.pivot=PivotGrip(wipe.close,deep)
        self.base_prefix=wipe.prefix.copy()
        # Fill extra replay space only with new public feedback commands.
        wipe.prefix=np.vstack([wipe.prefix,np.zeros((MAX_TICKS+4,20),dtype=np.float32)])

    def predict(self,obs):
        w=self.wipe
        t=4*len(w.cmd)
        p=self.pivot
        if t>=p.start-16 and t<w.cut:
            cmd=p.live(t,w.cmd[-1][-1],obs)
            if cmd is not None:
                assert np.isfinite(cmd).all() and np.all(cmd[16:]==0)
                if p.close is None:
                    assert cmd[15]>0
                    w.close=self.gate.close=t+4
                    w.cut=w.close+UP_TICKS
                if p.abort:
                    # Keep an open stationary hand for the rest of the preview.
                    w.close=self.gate.close=t+4
                    w.cut=t+UP_TICKS+4
                    if t+4>len(w.prefix):
                        w.prefix=np.vstack([w.prefix,np.tile(cmd,(512,1))])
                w.prefix[t:t+4]=cmd
                if p.close==t:
                    assert w.close==t and w.cut==t+UP_TICKS
                    print('Corrected close',t,p.turn,p.goal,flush=True)
        return super().predict(obs)


def run_trial(index):
    from wipe_trial import Wipe, Record, run, pending, atomic, W
    from wipe_anchor import Anchor
    from wipe_tilt import Pivot
    if not pending() or any((p/'STOP').exists() for p in (D,D.parent,W)):
        raise RuntimeError('Stopped or outside experiment window')
    assert index in (0,1,2)
    folder,s,spec,prefix=source(0 if index<2 else 2)
    dst=D/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w=Wipe(spec['model'],prefix,s['next_grip'])
    a=Anchor(spec['anchor'],spec['seed'],clearance=spec['clearance'],zone=spec['zone'])
    a.local_low=spec['local_low']
    a.pivot=Pivot(spec['zone'])
    a.dwell=spec['dwell']
    a.unload_enabled=spec['unload']
    a.min_samples=spec['min_samples']
    w.anchor=a
    live=AdjustedTransfer(w,index==1)
    p=live.pivot
    policy=Record(live)
    limit=len(prefix)+spec['ticks']+MAX_TICKS
    print('ASSISTED pre-close pivot',folder,index,p.start,limit,flush=True)
    result=run(policy,dst/'run',4,limit,rate=50,local_scene_seed=s['scene'])
    policy.save(dst/'robot.npz',4)
    issued=np.concatenate(w.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued,proposal=np.array(w.log))
    np.save(dst/'anchor.npy',np.asarray(a.log))
    atomic(dst/'wrist-evidence.json',json.dumps(live.gate.samples,indent=2))
    atomic(dst/'alignment.json',json.dumps(p.report,indent=2))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    hits={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent=np.asarray([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==issued.shape and np.allclose(sent,issued,rtol=1e-5,atol=1e-5)
    cut=p.start if p.correct or p.abort else len(prefix)
    assert np.array_equal(issued[:cut],prefix[:cut])
    if p.close is not None:
        assert (issued[p.start:p.close,15]>0).all() and (issued[p.close:,15]<0).all()
        assert (issued[p.start:w.cut,16:]==0).all()
    else:
        assert (issued[p.start:,15]>0).all()
    valid=bool(p.close is not None and live.passed and w.armed and
               ordered(dict(s,next_grip=p.close),hits,w.cut))
    credited=[k for k,t in hits.items() if valid and k.startswith('4b_wipe_')
              and t>=w.cut/50+.5 and (w.failed is None or t<w.failed/50)]
    retained=bool(valid and w.failed is None and result['steps']==limit and live.gate.retained())
    summary=dict(assisted=True,trial=index,scene=s['scene'],source=str(folder),cut=cut,limit=limit,
                 steps=result['steps'],prefix_sha256=sha256(prefix[:cut].tobytes()).hexdigest(),
                 original_close=p.start,next_grip=p.close,corrected=p.correct,deep=p.deep,
                 abort=p.abort,transfer_at=w.cut if p.close is not None else None,
                 armed=w.armed,fresh_handoff=live.passed,valid=valid,lost=w.failed,
                 scores=hits,credited=credited,retained_candidate=retained,
                 contact_index=getattr(a,'contact_index',None),withdraw_index=getattr(a,'withdraw',None),
                 floor_with_retention=retained and '4b_wipe_floor' in credited)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1:]==['--check']:
        from intent_wipe_check import check
        check()
    elif not sys.argv[1:]:
        run_trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or a Slurm array')

"""Hybrid, live observations only. Entry is the existing visually verified release.

The public root pose transports a multi-frame head-camera target across base
motion. Live wrist evidence is mandatory before a grasp. No score, simulator
state, environment identity, motion recording or time since reset is consumed.
Chain owns measured sponge retention and the subsequent wipe handoff.
"""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from g1_world_codec import observe
from night_chain_angle_policy import AngleSeat
from phase_advance import aligned
from sponge_follow import CAMS,Sponge,detect,green,wheels
from sponge_wrist_axis import axis,wrap
from tray_geometry import camera,plane,pixels

D=Path("out/recheck/hybrid-sponge")


def read(path):
    return json.loads(path.read_text())


def direction(yaw):
    return R.from_rotvec([0.,0.,float(yaw)]).as_matrix()


class Track:
    """Accumulate a stable world-frame sponge position while the hand is clear."""
    def __init__(self):
        fit=read(D/'fit.json')
        assert fit['split']=='train' and fit['support']==157
        self.height=fit['height']
        self.offset=np.array(fit['offset'])
        self.pose=np.array(fit['orientation'])
        self.hits=deque(maxlen=10)
        self.target=None
        self.yaw=None
        self.last=None
        self.stamp=None
        self.events=[]

    def update(self,obs,t):
        if self.stamp==t:return
        self.stamp=t
        q=obs['joint_pos']
        _,self.base=observe(q,obs['eef_pos'],obs['eef_quat'])
        head=obs[CAMS[0]]
        thumb=head[::7,::7]
        if self.last is not None and np.array_equal(self.last,thumb):return
        self.last=thumb.copy()
        detection=detect(head,q)
        if detection is None:return
        point,yaw=detection
        cam=camera(q)
        # Undo the old detector's nominal plane before calibrated backprojection.
        uv=pixels(cam,np.r_[point,.79])
        loc=plane(self.base@cam,uv,self.height)
        phi=float(yaw+np.arctan2(self.base[1,0],self.base[0,0]))
        if not np.isfinite(loc).all():return
        origin=self.base[:3,:3].T@(np.r_[loc,self.height]-self.base[:3,3])
        if not (.15<origin[0]<.86 and -.68<origin[1]<.36):return
        delta=np.linalg.norm(obs['eef_pos'][1,:2]-loc)
        # Only learn a new reference from unobstructed views. The grasping hand
        # fragments a green silhouette and corrupts the observed principal axis.
        if self.target is not None:
            if delta<.29 or abs(wrap(phi-self.yaw))>.25 or np.linalg.norm(loc-self.target[:2])>.018:
                return
        if self.hits and t-self.hits[-1][0]>12:self.hits.clear()
        self.hits.append((t,*loc,phi))
        if len(self.hits)<5:return
        data=np.array(self.hits)
        center=np.median(data[:,1:3],axis=0)
        angles=wrap(data[:,3]-data[0,3])
        heading=data[0,3]+np.median(angles)
        close=(np.linalg.norm(data[:,1:3]-center,axis=1)<.012)&(abs(wrap(data[:,3]-heading))<.21)
        if close.sum()<5:return
        if self.target is None:
            self.target=np.r_[center,self.height]
            self.yaw=float(heading)
            self.events.append(dict(tick=t,event='registered',samples=int(close.sum()),
                          observed_center=self.target.tolist(),yaw=self.yaw))


# Fit from open-hand observations in the earlier development runs. The model
# estimates lateral error in millimetres at the ordinary close, before contact.
CLOSING_ERROR=np.array([3.93658907,2.20029721,-2.84404692,-.19207822,.96569633,
                        -1.79814251,3.82573529,2.9044318,.60473428,2.54024207])
CENTER_MM=-1.159519


def intercept_window(rows):
    """Predict the closure offset from three consecutive open-hand frames."""
    a=np.asarray(rows,dtype=float)
    if a.shape!=(3,9) or not np.isfinite(a).all():return None
    # tick, three grip-frame target errors, marker (u,v,area), wheel speed, jaw
    x=a[-1]
    if (not np.all(np.diff(a[:,0])==4) or max(a[:,8])>=.45 or max(a[:,7])>=.01
            or not np.all((a[:,4]>40)&(a[:,4]<70)&(a[:,5]>33)&(a[:,5]<76)&(a[:,6]>50))
            or not 415<=x[6]<=590 or not -.060<x[1]<-.017
            or abs(x[2])>.033 or abs(x[3])>.068
            or a[-1,1]<=a[0,1] or a[-1,6]<=a[0,6]):return None
    b=x-a[0]
    return np.array([x[2]*100,b[2]*250,(x[4]-55.)/5,b[4]/2,(x[6]-470.)/100,
                     b[6]/150,x[1]*30,x[3]*20,(x[5]-52)/6,1.])


class OpenHand:
    """Apply one bounded approach correction while the gripper is open."""
    def __init__(self):
        self.frames=[]
        self.start=None
        self.offset=0.

    def adjust(self,hand,t,error,blob,speed,jaw,rot,dest,stable,eligible):
        if (not stable or jaw>=.45 or speed>=.01 or blob is None
                or not np.isfinite(np.r_[error,blob,jaw,speed]).all()):
            self.frames=[]
            return dest
        if self.start is None:
            self.frames=(self.frames+[np.r_[t,error,blob,speed,jaw]])[-3:]
            features=intercept_window(self.frames)
            if features is None or eligible:return dest
            prediction=float(features@CLOSING_ERROR)
            self.start=t
            if -4.<=prediction<0. or abs(prediction)>10.:return dest
            # Command lag leaves only a fraction of the requested offset
            # before finger closure. Retain the usual servo, workspace, speed
            # and camera checks. No yaw, base or gripper command is modified.
            self.offset=float(np.clip(1.30*(prediction-CENTER_MM),-5.,6.)*.001)
            hand.record(t,'open-hand correction',prediction_mm=prediction,
                        requested_mm=1000*self.offset,initial=error.tolist(),wrist=blob.tolist())
        if self.offset==0. or not 0<=t-self.start<60:return dest
        if (not 40<blob[0]<70 or not 33<blob[1]<76 or blob[2]<250 or
                abs(error[1])>.035 or error[0]>.006 or error[0]<-.065):return dest
        return np.clip(dest+rot[:,1]*self.offset,hand.lo,hand.hi)


class Guided(Sponge):
    """Use TRAIN grasp-frame offsets and retain live wrist veto and measured lift."""
    def __init__(self,track):
        super().__init__(True,True)
        self.track=track
        self.variant='guided'
        self.events=[]
        self.audit=[]
        self.corrections=[]
        self.failed=None
        self.last=None
        self.angle=None
        self.pivot=0.
        self.aim=None
        self.last_pose=None
        self.approach=None
        self.previous_position=None
        self.seen=0
        fit=read(Path("out/recheck/intent-wipe/fit.json"))
        self.mean=fit['angle_rad']
        self.tol=fit['bounds_rad'][2]

    def record(self,t,event,**kwargs):
        self.events.append(dict(tick=t,event=event,**kwargs))

    @torch.inference_mode()
    def act(self,policy,obs,raw,prev,t,y,flag):
        assert policy.allow_tick is not None and policy.allow_tick<=t
        assert not policy.seat.lost and prev.shape==(1,20)
        self.track.update(obs,t)
        cmd=prev.repeat(16,1).clone()
        cmd[:,16:]=0.
        cmd[:,15]=1.
        old=prev[0].numpy()
        z=float(obs['gripper_pos'][1])
        if policy.close_tick is not None:
            cmd[:,15]=-1.
            if z>1. and t-policy.close_tick<120:
                # Same measured lift as FinalDescent and the assisted W12 trials.
                hand=old[7:10]+np.clip(self.gain*(self.approach+self.lift-old[7:10]),-self.limit,self.limit)
                mode=getattr(policy,'lift_mode',None)
                if mode:
                    from feedback_lift import Lift
                    if not hasattr(self,'raise_model'):self.raise_model=Lift(mode)
                    hand,rotation=self.raise_model.predict(obs,old,hand,self.track.base)
                    cmd[:,10:14]=torch.as_tensor(rotation,dtype=cmd.dtype)
                cmd[:,7:10]=torch.as_tensor(hand)
            self.log.append([t,0,0,*cmd[0,7:10].tolist(),0.,0.,0.,1])
            return cmd
        if self.aim is None:
            if self.track.target is None or z>.45:
                policy.close=0
                self.log.append([t,0,1,*old[7:10].tolist(),0.,0.,0.,0])
                return cmd
            self.aim=self.track.target.copy()
            self.record(t,'approach',world=self.aim.tolist())
        B=self.track.base
        target=B[:3,:3].T@(self.aim-B[:3,3])
        angle=self.track.yaw-np.arctan2(B[1,0],B[0,0])
        if self.angle is None:self.angle=float(wrap(angle))
        self.angle+=float(wrap(angle-self.angle))
        sensor=R.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
        wrist=B[:3,:3].T@sensor
        position=B[:3,:3].T@(obs['eef_pos'][1]-B[:3,3])
        cur=position+wrist@self.track.offset
        distance=float(np.linalg.norm(cur[:2]-target[:2]))
        image=obs[CAMS[2]]
        fresh=self.last is not None and not np.array_equal(self.last,image)
        self.last=image.copy()
        blob=green(image) if fresh else None
        ax=axis(image) if blob is not None else None
        err=float(wrap(ax[0]-self.mean)) if ax is not None else None
        aligned_now=bool(aligned(blob,self.screen))
        local=np.zeros(3) if self.previous_position is None else B[:3,3]-self.previous_position
        self.previous_position=B[:3,3].copy()
        # The visual pivot imitates the validated PivotGrip maneuver. Recompute
        # the wrist goal around the observed object, rather than dragging it.
        if (err is not None and abs(err)>self.tol and aligned_now and distance<.038 and
              abs(cur[2]-target[2])<.055 and np.linalg.norm(local)<.003):
            current=R.from_matrix(wrist@self.track.pose.T).as_euler('xyz')[2]
            proposal=wrap(current-self.angle)+np.clip(.80*err,-.35,.35)
            correction=float(np.clip(proposal,-.32,.32))
            if abs(correction-self.pivot)>.025:
                self.pivot+=float(np.clip(correction-self.pivot,-.045,.045))
                self.corrections.append([t,err,self.pivot])
        rot=direction(self.angle+self.pivot)@self.track.pose
        if getattr(policy,'approach_planner',None):
            if not hasattr(self,'planner'):
                from feedback_grasp_plan import Approach
                self.planner=Approach(policy.approach_planner)
            rot=self.planner.plan(self,t,obs,rot,wrist,cur,target)
        goal=target-rot@self.track.offset
        # Drive to an expert-supported wrist workspace. The arm stays above the
        # contact plane during transit, then converges on the measured location.
        low=self.med+.24*(self.lo-self.med)
        high=self.med+.24*(self.hi-self.med)
        rest=goal-np.clip(goal,low,high)
        drive=np.clip(rest[:2]*self.drive,-.25,.25)
        drive[abs(drive)<.018]=0.
        if distance<.044 and np.all(goal[:2]>=self.lo[:2]) and np.all(goal[:2]<=self.hi[:2]):
            drive*=0.
        if hasattr(self,'planner'):
            drive=self.planner.adjust(self,t,goal,drive,obs)
        speed=float(np.linalg.norm(drive))
        stable=bool(speed<.01 and np.linalg.norm(local)<.003)
        dest=np.clip(goal,self.lo,self.hi)
        angle_error=float((R.from_matrix(wrist).inv()*R.from_matrix(rot)).magnitude())
        if not stable or distance>.048 or angle_error>.19:
            dest[2]=max(float(dest[2]),self.high)
        if getattr(policy,'preshape',False):
            if not hasattr(self,'open_hand'):self.open_hand=OpenHand()
            error=wrist.T@(target-position)-self.track.offset
            dest=self.open_hand.adjust(self,t,error,blob,speed,z,rot,dest,
                stable and distance<.058 and angle_error<.19,policy.close>0)
        prior=R.from_quat(old[10:14])
        delta=(prior.inv()*R.from_matrix(rot)).as_rotvec()
        ratio=min(.20,.10/max(np.linalg.norm(delta),1.e-8))
        next_rot=prior*R.from_rotvec(delta*ratio)
        shift=np.clip(np.maximum(self.gain,.17)*(dest-old[7:10]),-self.limit,self.limit)
        hand=old[7:10]+shift
        cmd[:,7:10]=torch.as_tensor(hand,dtype=cmd.dtype)
        cmd[:,10:14]=torch.as_tensor(next_rot.as_quat(),dtype=cmd.dtype)
        cmd[:,16:]=wheels(torch.as_tensor(np.r_[drive,0.],dtype=cmd.dtype)[None])
        local_error=wrist.T@(target-position)-self.track.offset
        eligible=bool(stable and z<.45 and err is not None and abs(err)<=self.tol and aligned_now
                    and abs(local_error[1])<.014 and np.linalg.norm(local_error)<.023
                    and angle_error<.105 and abs(cur[2]-target[2])<.018)
        policy.close=policy.close+1 if eligible else 0
        if policy.close>=2:
            policy.close_tick=t
            self.approach=hand.copy()
            cmd[:,15]=-1.
            self.record(t,'close',gap=local_error.tolist(),axis_rad=err,wrist=blob.tolist())
        self.history.append([t,*target[:2],self.angle,*cur,*goal,*drive,*(blob if blob is not None else [-1]*3),int(eligible)])
        self.log.append([t,len(self.track.hits),int(not fresh),*hand,*drive,0.,int(policy.close_tick is not None)])
        self.audit.append([t,*local_error.tolist(),angle_error,err,aligned_now,speed,stable,eligible])
        assert cmd.shape==(16,20) and torch.isfinite(cmd).all()
        return cmd


def install(policy,variant='guided'):
    """Install before Chain(policy). Reinstall after confirmed empty-grip reopen."""
    if variant!='guided':raise ValueError(variant)
    f=policy.finish
    if not hasattr(f,'_hybrid_track'):
        assert f.allow_tick is None and f.close_tick is None
        f.seat=AngleSeat()
        f._hybrid_track=Track()
        original=f.post
        def post(obs,raw,prev,t,released):
            if f.allow_tick is None:f._hybrid_track.update(obs,t)
            return original(obs,raw,prev,t,released)
        f.post=post
    assert f.close_tick is None
    f.close=0
    f.sponge=Guided(f._hybrid_track)
    return f.sponge

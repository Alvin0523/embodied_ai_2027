"""Post-install approach and conditional press from public GalBot robot observations.

The prefix is a prior assisted pickup and placement run. It ends before any
base motion here. All subsequent commands are computed from current feedback
and train-only statistical goals. This module has no evaluation interface.
"""
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch
from night_pose import measured, WHEELS
from tray_geometry import arms,transform
from night_close_fit import Side,features,predict,rotate,OUT
from frontier_replace import turn

cv2.setNumThreads(1)
HEAD='first_person_camera_rgb'
STEP=.010
SPIN=.045


def cap(v,bound):
    return v*min(1.,bound/(np.linalg.norm(v)+1.e-9))


def angle(a):
    return np.arctan2(np.sin(a),np.cos(a))


def feedback(obs):
    root=measured(obs)
    if root is None:
        return None
    grippers=np.asarray(obs['gripper_pos'])
    if grippers.shape!=(2,) or not np.isfinite(grippers).all():
        return None
    w=np.stack([transform(obs['joint_pos'],arm) for arm in arms])
    rot=w[:,:3,:3]
    return dict(root=root,grip=grippers,wrist=w[:,:3,3],rotation=rot,
                tip=w[:,:3,3]-.21*rot[:,:,0])


def hand(a):
    x=a[:14].reshape(2,7)
    return x[:,:3]-.21*Rot.from_quat(x[:,3:]).as_matrix()[:,:,0]


class SideView:
    def __init__(self):
        saved=torch.load(OUT/'side.pt',map_location='cpu',weights_only=True)
        self.model=Side().eval()
        self.model.load_state_dict(saved['weights'])
        self.threshold=saved['threshold']
        self.last=None
        self.good=0

    @torch.inference_mode()
    def probability(self,frame):
        if frame is None or frame.shape!=(480,640,3):
            return None
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(128,96),interpolation=cv2.INTER_AREA)
        fresh=np.ptp(small)>0 and (self.last is None or not np.array_equal(self.last,small))
        self.last=small
        if not fresh:
            return None
        x=torch.from_numpy(small).float()[None,None]
        return float(self.model(torch.nn.functional.avg_pool2d(x,4)).sigmoid().item())

    def update(self,frame):
        v=self.probability(frame)
        self.good=self.good+1 if v is not None and v>=self.threshold else 0
        return v


def can_realign(z,out,origin,anchor,history,t):
    """Require a stationary released base and fully clear hands before parking."""
    if len(history)<3:return False
    last=history[-3:]
    if (any(r.get('cleared',0)<11 or r.get('root')is None
            or r['tick']!=t-12+4*i for i,r in enumerate(last))
            or any(max(abs(np.asarray(r['grip'])))>=.04 for r in last)):return False
    delta=z['root']-origin
    shift=np.linalg.norm(delta[:2])
    yaw=abs(angle(delta[2]))
    center=rotate(anchor[:2]-rotate(delta[:2],-origin[2]),-angle(delta[2]))
    lag=np.linalg.norm(out[:14].reshape(2,7)[:,:3]-z['wrist'],axis=1)
    prev=np.asarray([r['root'] for r in last])
    return bool(np.all(np.isfinite(np.r_[z['root'],z['tip'].ravel(),lag,out,prev.ravel()]))
        and .06<yaw<=.155 and shift<=.04 and np.linalg.norm(center)>.41
        and np.max(np.abs(prev[:,:2]-z['root'][:2]))<.001
        and np.max(np.abs(angle(prev[:,2]-z['root'][2])))<.003
        and np.max(np.abs(out[16:]))<1.e-6 and np.min(out[14:16])>0.
        and max(abs(z['grip']))<.04 and max(lag)<.035
        and z['tip'][1,2]-anchor[2]>.095 and z['tip'][0,2]-anchor[2]>.22
        and np.linalg.norm(z['tip'][1]-z['tip'][0])>.26)


def can_brake(center,goal,landmark,tolerance):
    """Finish closer to the learned endpoint if the side landmark may drift out."""
    if not np.isfinite(np.r_[center,goal,landmark,tolerance]).all():return False
    y=lambda c:float(tolerance[1])-abs(float(c[1])-float(landmark[1]))
    return y(goal)<.016 or y(center)>=.008

class Approach:
    def __init__(self,prefix,pickup,release,mode):
        assert mode in ('clear','side','press')
        self.prefix,self.pickup,self.release,self.mode=prefix,pickup,release,mode
        self.cut=len(prefix)
        self.fit=json.loads((OUT/'route.json').read_text())
        self.poses=np.asarray(self.fit['tip'])
        self.rot=np.asarray(self.fit['orientation'])
        self.camera=SideView()
        self.cmd=[]
        self.history=[]
        self.log=[]
        self.loaded=self.clear=0
        self.invalid=None
        self.handoff=False
        self.stage='clear'
        self.since=self.cut
        self.right_clear=self.started=self.arrival=self.accepted=None
        self.press_at=self.withdraw_at=self.finished=None
        self.route=None
        self.k=1
        self.index=24
        self.hold=0
        self.cause=None
        self.fit_stop=False
        self.vprev=np.zeros(3)

    def capture(self,obs,t):
        if t<self.release-24:
            return
        z=feedback(obs)
        if z is None:
            self.invalid='invalid prefix feedback'
            return
        if t<=self.release:
            self.loaded=self.loaded+1 if 1.<z['grip'][1]<1.665 else 0
        if t==self.release:
            self.origin=z['root']
            self.anchor=z['tip'][1].copy()
            x=features(z['tip'],z['rotation'])[None]
            self.route=predict(self.fit['route'],x)[0]
            self.route[0]=0.
            if self.loaded<2:
                self.invalid='no loaded release'
        if t>self.release and self.route is not None:
            quiet=np.all(np.abs(z['grip'])<.45) and z['tip'][1,2]-self.anchor[2]>=.08
            self.clear=self.clear+1 if quiet else 0
        self.history.append(dict(tick=t,root=z['root'].tolist(),tip=z['tip'][1].tolist(),grip=z['grip'].tolist(),
                                 loaded=self.loaded,cleared=self.clear))

    def change(self,stage,t):
        self.stage=stage
        self.since=t
        self.hold=0

    def halt(self,reason,t):
        if self.stage!='stop':
            self.cause=reason
            self.change('stop',t)

    def drive_arm(self,out,z,goal,quats,which):
        # Interpolate tip and wrist rotation separately with measured lag limits.
        tips=hand(out)
        done=True
        for i in which:
            l=7*i
            if np.linalg.norm(out[l:l+3]-z['wrist'][i])<.065:
                target=Rot.from_quat(quats[i]).as_matrix()
                q=turn(out[l+3:l+7],target,SPIN)
                step=tips[i]+cap(goal[i]-tips[i],STEP)
                out[l:l+3]=step+.21*Rot.from_quat(q).as_matrix()[:,0]
                out[l+3:l+7]=q
            done=bool(done and np.linalg.norm(goal[i]-z['tip'][i])<.045
                      and np.linalg.norm(hand(out)[i]-goal[i])<.004
                      and abs(out[l+3:l+7]@quats[i])>.998)
        return done

    def begin(self,z,out,t):
        if self.invalid or self.route is None or self.clear<13:
            self.halt(self.invalid or 'unconfirmed release and withdrawal',t)
            return
        if np.linalg.norm(z['root'][:2]-self.origin[:2])>.04 or abs(angle(z['root'][2]-self.origin[2]))>.06:
            if not (getattr(self,'post_release',False) and self.mode=='press'
                    and can_realign(z,out,self.origin,self.anchor,self.history,t)):
                self.halt('mobile handoff drift',t)
                return
            self.restore_yaw=True
            self.yaw_limit=abs(angle(z['root'][2]-self.origin[2]))+.012
        if not (.35<np.linalg.norm(self.anchor[:2])<.80 and
                -2.6<self.route[-1,2]<-.7 and np.isfinite(self.route).all()):
            self.halt('route outside approach range',t)
            return
        self.handoff=True
        self.first=hand(out)
        self.q0=out[:14].reshape(2,7)[:,3:].copy()
        self.high=self.first.copy()
        self.high[1,2]=max(float(self.poses[6,1,2]),self.first[1,2])

    def restore(self,out,z,pose,lag,t):
        """Both arms parked. Correct yaw in place before following the learned route."""
        if (t-self.since>160 or not np.isfinite(np.r_[pose,lag,z['grip'],z['tip'].ravel()]).all()
                or np.linalg.norm(pose[:2])>.04 or abs(pose[2])>self.yaw_limit
                or max(lag)>.045 or np.max(np.abs(z['grip']))>.04 or np.min(out[14:16])<=0.
                or np.min(z['tip'][:,2])<self.anchor[2]+.20
                or np.linalg.norm(z['tip'][1]-z['tip'][0])<.26):
            self.halt('heading recovery clearance or tracking',t)
            return
        # A stopped wheel command can relax a few milliradians. Preserve
        # the entry requirement, then use a narrower band than the original
        # 60 mrad handoff until all four stationary readings have arrived.
        limit=.033 if self.hold>0 and abs(self.vprev[2])<1.e-6 else .025
        wanted=0. if abs(pose[2])<=limit else float(np.clip(-2.5*pose[2],-.15,.15))
        self.vprev[:2]=0.
        self.vprev[2]+=np.clip(wanted-self.vprev[2],-.09,.09)
        out[16:]=WHEELS@self.vprev
        self.hold=self.hold+1 if not wanted and abs(self.vprev[2])<1.e-6 else 0
        if self.hold>=4:
            # Resume only inside the original position and heading limits.
            self.restore_yaw=False
            self.hold=0
            self.since=t
            self.heading_restored=t

    def drive(self,out,pose,t):
        # Track successive waypoints in the release frame, with body-frame
        # conversion at each observation. Never integrate nominal wheel motion.
        while True:
            e=self.route[self.k]-pose
            e[2]=angle(e[2])
            if self.k<24 and np.linalg.norm(e[:2])<.046 and abs(e[2])<.08:
                self.k+=1
            else:
                break
        desired=np.r_[cap(2.5*rotate(e[:2],-pose[2]),.28),np.clip(2.6*e[2],-.45,.45)]
        # A stationary base close to the target can dither at the yaw
        # boundary. Require a tight translation and the demonstrated side
        # landmark for that exception. Three fresh images still gate pressing.
        relaxed=False
        if self.k==24 and getattr(self,'compliant',False):
            center=rotate(self.anchor[:2]-pose[:2],-pose[2])
            stable=np.all(abs(center-self.fit['landmark'])<=self.fit['tolerance'])
            small=np.linalg.norm(self.vprev[:2])<.055
            self.close_enough=getattr(self,'close_enough',0)+1 if (
                stable and small and np.linalg.norm(e[:2])<.020 and abs(e[2])<.080) else 0
            relaxed=self.close_enough>=6
            if relaxed:self.pose_accepted=True
        ready=True
        if self.k==24 and getattr(self,'brake_margin',False):
            center=rotate(self.anchor[:2]-pose[:2],-pose[2])
            endpoint=self.route[24]
            goal=rotate(self.anchor[:2]-endpoint[:2],-endpoint[2])
            ready=can_brake(center,goal,self.fit['landmark'],self.fit['tolerance'])
            if not ready and np.linalg.norm(e[:2])<.036 and abs(e[2])<.055:
                self.approach_extension=getattr(self,'approach_extension',0)+1
        if self.k==24 and ready and ((np.linalg.norm(e[:2])<.036 and abs(e[2])<.055)
                           or relaxed or (getattr(self,'pose_accepted',False) and
                             np.linalg.norm(e[:2])<.028 and abs(e[2])<.085)):
            desired[:]=0.
            self.hold+=1
        else:
            self.hold=0
        self.vprev+=np.clip(desired-self.vprev,[-.06,-.06,-.09],[.06,.06,.09])
        out[16:]=WHEELS@self.vprev
        if self.hold>=4 and np.linalg.norm(self.vprev)<.01:
            out[16:]=0.
            self.arrival=t
            self.change('view',t)

    def live(self,obs,t):
        out=self.cmd[-1][-1].copy()
        out[16:]=0.
        z=feedback(obs)
        if z is None:
            self.halt('pose disagreement',t)
            return out
        if t==self.cut:self.begin(z,out,t)
        if not self.handoff:
            return out
        pose=np.r_[rotate(z['root'][:2]-self.origin[:2],-self.origin[2]),angle(z['root'][2]-self.origin[2])]
        center=rotate(self.anchor[:2]-pose[:2],-pose[2])
        lag=np.linalg.norm(out[:14].reshape(2,7)[:,:3]-z['wrist'],axis=1)
        tip=z['tip']
        flex=False
        ctl=getattr(self,'coordinated',None)
        if (getattr(self,'compliant',False) and self.stage=='stroke' and ctl is not None
            and self.accepted is not None and self.camera.good>=3 and 1<=ctl.i<=13
            and out[14]>0 and abs(z['grip'][1])<.45 and lag[0]<.085):
            # The open left fingers can bend under lid load. Bound both
            # duration and magnitude using TRAIN peak p90 and span p95.
            flex=bool(.45<z['grip'][0]<=.685)
            if flex:
                if getattr(self,'flex_start',None) is None:self.flex_start=t
                flex=t-self.flex_start<=28
        if max(lag)>.115 or (np.max(abs(z['grip']))>.45 and not flex):
            self.halt('tracking error or fingers no longer open',t)
        if (self.stage in ('park','drive','view','stroke','retreat','done')
                and tip[1,2]<self.anchor[2]+.18):
            self.halt('right hand lost clearance',t)
        if self.stage in ('drive','view','stroke') and np.linalg.norm(center)<.385:
            self.halt('insufficient base clearance',t)
        if self.stage in ('clear','park') and t-self.since>300:
            self.halt('withdrawal timeout',t)
        if self.stage=='drive' and t-self.since>1300:
            self.halt('route timeout',t)
        view=None
        if self.stage=='clear':
            if self.drive_arm(out,z,self.high,self.q0,(1,)) and tip[1,2]>self.anchor[2]+.20:
                self.right_clear=t
                self.change('park',t)
        elif self.stage=='park':
            if self.drive_arm(out,z,self.poses[9],self.rot[9],(0,1)):
                self.started=t
                self.change('done' if self.mode=='clear' else 'drive',t)
        elif self.stage=='drive':
            if getattr(self,'restore_yaw',False):
                self.restore(out,z,pose,lag,t)
            else:self.drive(out,pose,t)
        elif self.stage=='view':
            view=self.camera.update(obs.get(HEAD))
            # Verify the learned terminal approach from achieved base and public
            # hand memory. No terminal motion on an uncertain or stale image.
            aligned=np.all(abs(center-self.fit['landmark'])<=self.fit['tolerance'])
            if aligned and self.camera.good>=3:
                self.accepted=t
                self.change('stroke' if self.mode=='press' else 'done',t)
            elif t-self.since>=140:
                self.halt('side view or geometric agreement missing',t)
        elif self.stage=='stroke' and getattr(self,'coordinated',None) is not None:
            if self.press_at is None:self.press_at=t
            self.coordinated.drive(self,obs,z,lag,out,t)
        elif self.stage=='stroke':
            if self.press_at is None:self.press_at=t
            reached=self.drive_arm(out,z,self.poses[self.index],self.rot[self.index],(0,))
            if reached:
                self.index+=1
                self.since=t
            if self.index>30 or t-self.since>100 or lag[0]>.080:
                self.fit_stop=self.index<=30
                self.withdraw_at=t
                self.index=31 if self.index>28 else 33
                self.change('retreat',t)
        elif self.stage=='retreat':
            if self.drive_arm(out,z,self.poses[self.index],self.rot[self.index],(0,)):
                self.index+=1
                self.since=t
                if self.index==34:
                    self.finished=t
                    self.change('done',t)
            if t-self.since>180:self.halt('withdrawal tracking',t)
        self.log.append(dict(tick=t,phase=self.stage,pose=pose.tolist(),center=center.tolist(),
            index=self.index,k=self.k,lag=lag.tolist(),tip=tip.tolist(),grip=z['grip'].tolist(),
            view=view,match=self.camera.good,restoring_heading=getattr(self,'restore_yaw',False)))
        return out

    def predict(self,obs):
        t=len(self.cmd)*4
        if t<self.cut:
            self.capture(obs,t)
            a=self.prefix[t:t+4].copy()
        else:
            out=self.live(obs,t)
            a=np.tile(out,(4,1))
            assert (out[14:16]>0).all() and np.max(abs(out[16:]))<=1.
            assert self.stage=='drive' or np.all(out[16:]==0.)
            assert np.max(np.linalg.norm((out[:14]-self.cmd[-1][-1,:14]).reshape(2,7)[:,:3],axis=1))<.023
        assert a.shape==(4,20) and np.isfinite(a).all()
        self.cmd.append(a)
        return a

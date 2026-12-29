"""Live, side-view-authorized whole-body lid closing.

The regressor is trained on public arm/base poses aligned using offline
hinge labels. It has no episode identifiers, observations or action tapes.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from night_pose import WHEELS
from frontier_replace import turn


def limit(v,cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1.e-9))


def rot6(x):
    x=x.reshape(3,2)
    a=x[:,0]/max(1.e-7,np.linalg.norm(x[:,0]))
    b=x[:,1]-a*(x[:,1]@a)
    b=b/max(1.e-7,np.linalg.norm(b))
    z=np.column_stack([a,b,np.cross(a,b)])
    if abs(np.linalg.det(z)-1.)>1.e-4:raise ValueError("unusable predicted orientation")
    return z


def project(f,base,tip):
    obs=np.r_[base,tip]
    h=np.clip((obs-f['mu'])/f['scale'],-1.8,1.8)
    if f['choice']=='body':h[3:]=0.
    centers=np.array(f['median'])
    model=centers+(h@np.array(f['weight'])).reshape(centers.shape)
    return model


def hand_margin(body,hand):
    """Bounded extra standoff when the parked hand enters the closing sweep."""
    approach=body[0]+np.cos(body[2])*hand[0]-np.sin(body[2])*hand[1]
    # Keep a small separation from the lip. Do not alter the learned left
    # hand target, only the position from which the arm reaches it.
    return float(np.clip(approach+.367,0.,.030)) if approach>-.352 else 0.

class Coupled:
    def __init__(self,initial,disk,mode):
        assert mode in ('coupled','momentum')
        fit=json.loads(Path('out/recheck/field/hinge-v1.json').read_text())
        assert fit['split']=='train' and fit['total']==683 and fit['episodes']==192
        self.model=fit['model']
        self.origin=np.array(disk,dtype=float,copy=True)
        self.origin[2]=initial[2]-fit['mount_height']
        self.force=.55 if mode=='coupled' else .78
        self.profile=None
        self.i=0
        self.relax=False
        self.v=np.zeros(3)
        self.log=[]

    def drive(self,route,obs,z,lag,out,t):
        if (route.accepted is None or route.camera.good<3 or not route.handoff
            or not np.isfinite(self.origin).all() or route.clear<13):
            route.halt('missing camera or withdrawal confirmation',t)
            return
        body=z['root']
        B=Rotation.from_rotvec([0.,0.,body[2]]).as_matrix()
        relative=np.r_[body[:2]-self.origin[:2],body[2]]
        W=Rotation.from_quat(obs['eef_quat'][0]).as_matrix()*[1.,-1.,-1.]
        wt=obs['eef_pos'][0]-.21*W[:,0]
        measured=wt-self.origin
        if self.profile is None:
            if not (-1.08<relative[0]<-.59 and abs(relative[1])<.43 and abs(relative[2])<.47):
                route.halt('closing approach outside demonstrated workspace',t)
                return
            self.profile=project(self.model,relative,measured)
            self.extra=0.
            if getattr(self,'hand_guard',False):
                self.extra=hand_margin(self.profile[14,:3],z['tip'][1])
                if self.extra:
                    # Ease in before the projected hand overlap. The solved
                    # world-frame lid contact target remains unchanged.
                    u=np.clip((np.arange(len(self.profile))-1)/9.,0.,1.)
                    self.profile[:,0]-=self.extra*u*u*(3.-2.*u)
            self.since=t
            self.start=t
            self.initial=relative.copy()
        if (np.linalg.norm(relative[:2]-self.initial[:2])>.49 or relative[0]>-.60 or
            not np.isfinite(measured).all() or np.linalg.norm(measured[:2])>1.05 or
            abs(relative[2])>.49 or np.linalg.norm(z['tip'][0]-z['tip'][1])<.20):
            route.halt('closing workspace or clearance',t)
            return
        target=self.profile[self.i]
        # Bound the residual between expert command and achieved pose.
        # This retains a small directed lead during pressure on the lid.
        lead=limit(target[6:9]*self.force,.060)
        arm=target[3:6]
        turn_goal=B.T@rot6(target[9:15])
        base_err=target[:3]-relative
        base_err[2]=np.clip(base_err[2],-.12,.12)
        decel=self.i>=len(self.profile)-2
        if decel:
            desired=np.zeros(3)
        else:
            desired=np.r_[limit(2.6*(B[:2,:2].T@base_err[:2]),.18),np.clip(1.8*base_err[2],-.19,.19)]
        if lag[0]>.088 or lag[1]>.072:desired*=.25
        self.v+=np.clip(desired-self.v,-.045,.045)
        out[16:]=WHEELS@self.v
        curr=out[:3]-.21*Rotation.from_quat(out[3:7]).as_matrix()[:,0]
        goal=z['tip'][0]+B.T@(arm+lead-measured)
        if lag[0]<.082:
            q=turn(out[3:7],turn_goal,.040)
            dest=curr+limit(goal-curr,.012)+.21*Rotation.from_quat(q).as_matrix()[:,0]
            if np.linalg.norm(dest-z['wrist'][0])<.098:
                out[:3]=dest
                out[3:7]=q
        # Phase is advanced by feedback on the observed wrist and base.
        # A press can involve compliant lag along the force axis.
        eu=float(np.linalg.norm(arm-measured))
        dist=float(np.linalg.norm(base_err[:2]))
        gap=float(np.linalg.norm(goal-curr))
        contact=3<=self.i<=12
        near=dist<.046 or decel
        ready=near and (eu<.038 or (contact and eu<.085 and gap<.050))
        if not near and eu<.035 and dist<.065 and t-self.since>64:ready=True
        self.log.append(dict(tick=t,step=self.i,error=eu,command_gap=gap,body_error=dist,extra_clearance=self.extra,
                             velocity=self.v.tolist(),observed=measured.tolist(),achieved=relative.tolist(),
                             hand_goal=arm.tolist(),body_goal=target[:3].tolist(),ready=bool(ready)))
        if ready and self.i+1<len(self.profile):
            self.i+=1
            self.since=t
            if self.i>=14 and route.withdraw_at is None:route.withdraw_at=t
        elif ready and np.linalg.norm(self.v)<1.e-5:
            out[16:]=0.
            route.finished=t
            route.change('done',t)
        elif t-self.since>188 or t-self.start>1550:
            route.halt('whole-body press did not progress',t)

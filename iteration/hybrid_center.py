"""One short lateral centering pass for a gross right-hand pre-grasp miss.

Install after any ordinary Recenter wrapper. The original permit, wrist
visibility veto and gripper requests stay in control. This module only moves
right-arm XY during a measured open, stationary-base approach. Inputs are
public observations, already issued action history and learned proposals.
"""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from g1_world_codec import observe
from intent_replace import Proposal,CAM
from intent_recenter import Recenter

FIT=Path('out/recheck/claude-evidence/center-fit.json')
SHA='3b70fda3d2595c89bc0557b032a0401e017197fec32db201b7163c0fdf6b6838'


class Lateral:
    """Two fresh corroborating views, a single pass and a finite budget."""
    def __init__(self):
        raw=FIT.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=SHA:
            raise ValueError('unexpected public-pose fit')
        self.coef=np.asarray(json.loads(raw)['coef'])
        self.active=False
        self.done=False
        self.previous=None
        self.sign=0
        self.events=[]
        self.remaining=.080

    def reset(self):
        self.previous=None
        if self.active:
            self.done=True
            self.active=False

    def stop(self):
        self.reset()
        self.done=True

    def propose(self,obs,out,asked,view):
        # Called only while authorized. Stop at the first actual close.
        if self.done:return None
        try:
            prev=np.asarray(obs['actions'])
            g=np.asarray(obs['gripper_pos'])
            q=np.asarray(obs['joint_pos'])
            p=np.asarray(obs['eef_pos'])
            r=np.asarray(obs['eef_quat'])
            if (prev.shape!=(19,) or g.shape!=(2,) or q.shape!=(77,) or p.shape!=(2,3)
                    or r.shape!=(2,4) or out.shape!=(16,20)
                    or not all(np.isfinite(v).all()for v in (prev,g,q,p,r,out,view))
                    or np.max(abs(np.linalg.norm(r,axis=1)-1))>.02
                    or np.max(abs(np.linalg.norm(out[:4,10:14],axis=1)-1))>.02):
                self.stop()
                return None
            if prev[15]<=0 or np.any(out[:4,15]<=0):
                self.stop()
                return None
            if (asked or view>=.35 or abs(g[1])>=.45 or abs(q[69])>=.45
                    or np.max(np.abs(prev[16:]))>=.01 or np.max(np.abs(out[:4,16:]))>=.01):
                return None
            _,root,side,rot=observe(q,p,r,return_sides=True)
            U=root[:3,:3]
            if (U[2,2]<.997 or np.linalg.norm(side[0]-side[1])>.004 or
                    np.linalg.norm(rot[0]-rot[1])>.01):
                return None
            axis=Rotation.from_quat(r[1]).as_matrix()[:,0]
            tip=p[1]-.21*axis
            # Above the approach plane only. Never drag across a low contact.
            if not (1.085<=tip[2]<=1.19 and axis[2]>.56 and axis[0]>0):
                return None
            center=np.r_[1.,axis]@self.coef
            error=center[:2]-tip[:2]
            sign=float(np.sign(error[0]))
            if (abs(error[0])<(.065 if self.active else .10) or
                    abs(error[1])>.11 or np.linalg.norm(error)>.185):
                return None
            proposal=out[:4,7:10]-.21*Rotation.from_quat(out[:4,10:14]).as_matrix()[:,:,0]
            future=proposal@U.T+root[:3,3]
            residual=center[:2]-future[:,:2]
            if (residual[-1,0]*sign<.06 or abs(residual[-1,1])>.14
                    or np.min(residual[:,0]*sign)<.035):
                return None
            # Solve the world XY -> command XY mapping exactly. This retains
            # the learned height channel and does not alter wrist rotation.
            direction=np.linalg.solve(U[:2,:2],np.array([sign,0.]))
            direction/=np.linalg.norm(direction)
            return dict(error=error,sign=sign,direction=direction,tip=tip,
                        forecast_error=residual[-1],center=center)
        except (KeyError,ValueError,TypeError,FloatingPointError,IndexError,np.linalg.LinAlgError):
            self.stop()
            return None

    def apply(self,obs,out,asked,view,classifier):
        x=self.propose(obs,out,asked,view)
        if x is None:
            self.reset()
            return out
        image=obs.get(CAM)
        if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
            self.reset()
            return out
        sample=image[::6,::6,0]
        if np.ptp(sample)==0 or (self.previous is not None and np.array_equal(sample,self.previous[0])):
            self.reset()
            return out
        old=float(classifier(image))
        if not .90<=old<=1.00001:
            self.reset()
            return out
        prior=self.previous
        self.previous=(sample.copy(),x['error'])
        if prior is None:return out
        if x['sign']*prior[1][0]<=0 or np.linalg.norm(prior[1]-x['error'])>.035:
            self.reset()
            return out
        if self.active and self.sign!=x['sign']:
            self.stop()
            return out
        self.active=True
        self.sign=x['sign']
        amount=min(.020,self.remaining,.25*abs(x['forecast_error'][0]))
        delta=x['direction']*amount
        changed=out.copy()
        changed[:4,7:9]+=np.array([.50,.75,1.,1.])[:,None]*delta[None,:]
        self.remaining-=amount
        self.events.append(dict(kind='center',step=len(self.events),p_old=old,view=float(view),
            delta=delta.tolist(),remaining=float(self.remaining),tip=x['tip'].tolist(),
            center=x['center'].tolist(),error=x['error'].tolist(),forecast_error=x['forecast_error'].tolist()))
        if self.remaining<=1e-6 or len(self.events)>=5:self.stop()
        assert self.remaining>=-1e-7 and (changed[:4,15]>0).all()
        assert np.array_equal(changed[:,:7],out[:,:7]) and np.array_equal(changed[:,9:],out[:,9:])
        assert np.array_equal(changed[4:],out[4:])
        return changed


class Center:
    def __init__(self,wrist):
        self.wrist=wrist
        self.direct=wrist.wrist if isinstance(wrist,Recenter) else wrist
        if getattr(self.direct,'mode',None)!='veto':
            raise ValueError('expected learned wrist veto')
        self.intent=wrist.intent if isinstance(wrist,Recenter) else Proposal()
        self.lateral=Lateral()
        self.events=[]
        self.calls=0

    def identify(self,rgb):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        image=cv2.resize(gray,(128,96),interpolation=cv2.INTER_AREA)
        return float(self.intent.identify(image[None])[0,0])

    def observe(self,obs):
        self.lateral.reset()
        return self.wrist.observe(obs)

    def predict(self,obs):
        self.calls+=1
        n=len(getattr(self.wrist,'events',[]))
        out=self.wrist.predict(obs)
        self.events.extend(getattr(self.wrist,'events',[])[n:])
        # Never superimpose a correction on the existing rejected-grip move.
        if getattr(self.wrist,'attempted',False):
            self.lateral.stop()
            return out
        _,view,_,_,asked,_=self.direct.log[-1]
        n=len(self.lateral.events)
        out=self.lateral.apply(obs,out,bool(asked),view,self.identify)
        for event in self.lateral.events[n:]:
            self.events.append(dict(call=self.calls,**event))
        return out


def install(policy):
    if isinstance(policy.wrist,Center):
        raise ValueError('duplicate centering')
    policy.wrist=Center(policy.wrist)
    return policy.wrist


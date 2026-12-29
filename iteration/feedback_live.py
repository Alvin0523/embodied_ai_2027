"""Post-authorization camera recovery and learned wrist refinement. No episode clock or scorer."""
from collections import deque
import numpy as np
import torch
from hybrid_lid import reduce,crop
from settled_lid import motion
from intent_replace import Proposal,CAM

class RecoveryEvidence:
    def __init__(self):
        self.valid=0
        self.active=False

    def step(self,original,extra,delta,fresh,p):
        values=np.array([original,extra,delta,*p])
        if not fresh or not np.isfinite(values).all() or max(p)>1 or max(original,extra)>1.001:
            self.valid=0
            self.active=False
            return False
        # Both trained heads plus a template and a quiet lid must agree.
        detail=min(p)
        new=delta<.065 and detail>.997 and original>.30 and max(original,extra)>.48
        keep=delta<.090 and detail>.980 and original>.28 and max(original,extra)>.44
        self.valid=self.valid+1 if new else 0
        self.active=bool(self.valid>=12 or (self.active and keep))
        return self.active

class Reacquire:
    def __init__(self,lid):
        self.lid=lid
        self.buf=deque(maxlen=13)
        self.witness=RecoveryEvidence()
        self.report=[]

    def __getattr__(self,k):
        return getattr(self.lid,k)

    @torch.inference_mode()
    def update(self,rgb):
        score,normal=self.lid.update(rgb)
        # Leave the first authorization, and its existing interlocks, intact.
        if normal or not self.parent.authorized or self.parent.transfer is None:
            self.buf.clear()
            self.witness=RecoveryEvidence()
            return score,normal
        self.buf.append(reduce(torch.from_numpy(crop(rgb))[None])[0])
        x=torch.stack((self.buf[-1],self.buf[0]))[None]
        p=[float(m(x).sigmoid()[0]) for m in self.models]
        original,extra=map(float,self.base.audit[-1][:2])
        delta=motion(self.base.patches) if len(self.base.patches)==21 else 1.
        before=self.witness.active
        ok=self.witness.step(original,extra,delta,self.base.repeat==0 and len(self.buf)==13,p)
        self.report.append([len(self.base.log)-1,original,extra,delta,*p,int(ok)])
        if before!=ok:print('Lid visible again' if ok else 'Lid check paused',self.report[-1],flush=True)
        return score,ok

class WristFeedback:
    """Use a supervised 3D target only on a rejected close. Retain the original veto."""
    def __init__(self,inner,do_reach):
        self.inner=inner
        self.direct=getattr(inner,'direct',getattr(inner,'wrist',inner))
        assert self.direct.mode=='veto'
        self.intent=inner.intent
        self.do_reach=do_reach
        self.report=[]
        self.recent=deque(maxlen=3)
        self.last=None
        self.remaining=.045

    def __getattr__(self,k):
        return getattr(self.inner,k)

    def observe(self,obs):
        self.recent.clear()
        self.last=None
        return self.inner.observe(obs)

    def predict(self,obs):
        out=self.inner.predict(obs)
        prob,view,near,closed,asked,approved=self.direct.log[-1]
        entry=dict(request=asked,was_closed=closed,approved=approved,wrist=view,near=near,grip=prob)
        self.report.append(entry)
        if closed or approved or not self.do_reach:return out
        prev=np.asarray(obs['actions'])
        # No commands during transport. The proposed contact is computed in the
        # measured base frame, not by repeatedly adding a predicted residual.
        if (prev[15]<=0 or abs(float(obs['gripper_pos'][1]))>=.45
            or np.abs(out[:4,16:]).max()>.01 or np.abs(prev[16:]).max()>.01
            or np.min(out[:4,15])<=0 or CAM not in obs or self.remaining<.0001):
            self.recent.clear()
            return out
        pred=self.intent(obs,'old')
        image=obs[CAM][::6,::6,0]
        fresh=np.ptp(image)>0 and (self.last is None or not np.array_equal(self.last,image))
        self.last=image.copy()
        delta=np.asarray(pred['delta_m'])
        confidence=float(pred['probabilities'][0])
        target=np.asarray(pred['tip_target_in_base'])
        entry.update(old=confidence,delta=delta.tolist())
        if not fresh or confidence<.9 or not (.001<np.linalg.norm(delta)<.045):
            self.recent.clear()
            return out
        self.recent.append((target,asked))
        if len(self.recent)<3 or not any(v for _,v in self.recent):return out
        median=np.median([g for g,_ in self.recent],axis=0)
        if np.linalg.norm(median-target)>.008:return out
        from scipy.spatial.transform import Rotation
        tip_now=target-delta
        desired=median+.21*Rotation.from_quat(out[0,10:14]).as_matrix()[:,0]
        raw=desired-prev[7:10]
        if not np.isfinite(raw).all() or np.linalg.norm(raw)>.06:return out
        drive=raw*.50
        drive[2]=np.clip(drive[2],-.003,.003)
        drive*=min(1.,min(.006,self.remaining)/max(1e-8,np.linalg.norm(drive)))
        new=out.copy()
        new[:4,7:10]=prev[7:10]+drive
        self.remaining-=float(np.linalg.norm(drive))
        entry.update(adjustment=drive.tolist(),current=tip_now.tolist())
        assert self.remaining>=-1e-7 and np.array_equal(new[:,10:],out[:,10:]) and np.array_equal(new[:,:7],out[:,:7])
        return new

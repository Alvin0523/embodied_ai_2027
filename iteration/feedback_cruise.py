"""Split the loaded transport into a measured free-space carry and a pivot.

The inherited controller provides the whole-body proposal. Limit concurrent
uprighting only when the distal joints are moving into the negative stop.
Observations and the previous accepted action are the only live inputs.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from hybrid_wipe import _fresh,_measured
from feedback_roll import LiveWipe as Base

def toward(rot,target,limit):
    vector=(rot.inv()*target).as_rotvec()
    return rot*R.from_rotvec(vector*min(1.,limit/max(1.e-9,np.linalg.norm(vector))))

def risky(diagonal,q,tip,gap):
    return bool(diagonal and tip[2]>1.275 and gap>.240 and q[60]<-.18 and q[64]<-.83)

class LiveWipe(Base):
    def __init__(self,*a,scheme,**kw):
        super().__init__(*a,tracking=True,**kw)
        assert scheme in ('cruise','steer')
        self.scheme=scheme
        self.diagonal=None
        self.transfer_trace=[]
        self.reference=None
        self.clear=0
        self.released=False
    def _command(self,obs,prev,sample):
        out=super()._command(obs,prev,sample)
        if (self.failed is not None or self.done or self.turning or self.pressure is not None
                or self.transport is None or self.released or not self.gate.retained() or not _fresh(sample)):
            return out
        if self.align is not None:return out
        tips,local,root,frame=_measured(obs)
        tip=tips[1]
        q=obs['joint_pos']
        gap=float(np.linalg.norm(self.goal-tip[:2]))
        prior=R.from_quat(prev[10:14])
        x=prior.as_matrix()[:,0]
        if self.diagonal is None:self.diagonal=bool(x[0]<-.5 and x[1]<-.24)
        measured=R.from_matrix(frame.T@(R.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]))
        if self.reference is None:
            if not risky(self.diagonal,q,tip,gap):return out
            self.reference=local.copy()
            self.r0=measured
            self.load=sample['angle']
            self.initial=float(tip[2])
        # Resume the trained orientation envelope on approach, with a
        # separate handoff guard in Entry and fresh load checks throughout.
        self.clear=self.clear+1 if q[60]>-.11 and q[64]>-.95 else 0
        if gap<.175 or self.clear>=4:
            self.released=True
            self.transfer_trace.append(dict(tick=self.diag,release=gap,clear=self.clear))
            return out
        angle=(measured.inv()*prior).magnitude()
        lag=np.linalg.norm(local-prev[7:10])
        if (abs(sample['angle']-self.load)>.060 or tip[2]<self.initial-.068 or
                len(self.transfer_trace)>126 or lag>.115 or angle>1.02):
            self._fail('unable to maintain free-space loaded pose')
            row=prev.copy()
            row[16:]=0.
            return row
        # The base retains its live target. Restore the measured high posture
        # instead of allowing the carry proposal to wind up at the limit.
        aim=self.r0
        if self.scheme=='steer':
            # Bring the held tool farther toward the unobstructed side of
            # the arm before the learned pivot resumes.
            aim=R.from_rotvec([0.,0.,.155])*aim
        chosen=toward(prior,aim,.022)
        desired=self.reference.copy()
        desired[2]+=np.clip(self.initial-tip[2],-.008,.018)
        if angle>.47:
            chosen=toward(prior,measured,.027)
            out[16:]*=.48
        out[7:10]=prev[7:10]+np.clip(desired-prev[7:10],-.004,.004)
        out[10:14]=chosen.as_quat()
        self.anchor.orientation=torch.as_tensor(chosen.as_matrix()[:2].copy().reshape(-1),dtype=torch.float32)
        self.transfer_trace.append(dict(tick=self.diag,lag=float(lag),angle=float(angle),gap=gap,
                  tip=tip.tolist(),joints=np.array(q)[[60,62,64]].tolist()))
        return out

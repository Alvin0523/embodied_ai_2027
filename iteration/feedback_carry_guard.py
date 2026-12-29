"""Protect a loaded carry against wrist-limit drift without reading simulator state."""
from pathlib import Path
import json
import torch,numpy as np
from scipy.spatial.transform import Rotation
from hybrid_wipe import _fresh,_measured
from feedback_roll import LiveWipe as Base

def pivot(old,amount):
    mat=Rotation.from_quat(old[10:14]).as_matrix()
    updated=mat@Rotation.from_rotvec([0.,-amount,0.]).as_matrix()
    return updated,.21*(updated[:,0]-mat[:,0])

def guard(q,lag,tip,gap,diagonal):
    # Do not use an absolute-value stop. A positive distal angle occurs on
    # valid approaches. The risk is inward motion into the negative branch.
    return bool(diagonal and gap>.17 and tip[2]>1.25 and
                q[64]<-1.50 and lag[1]>.035 and q[60]<-.04)

class LiveWipe(Base):
    def __init__(self,*a,scheme,**kw):
        super().__init__(*a,tracking=True,**kw)
        assert scheme in ('swing','brake')
        self.scheme=scheme
        self.deflected=0.
        self.risk=self.braking=self.recovered=0
        self.diagonal=None
        self.transfer_trace=[]
    def _command(self,obs,prev,sample):
        row=super()._command(obs,prev,sample)
        if (self.failed is not None or self.done or self.align is not None or self.pressure is not None
                or self.transport is None or self.turning or not self.gate.retained() or not _fresh(sample)):return row
        tips,local,root,frame=_measured(obs)
        tip=tips[1]
        gap=float(np.linalg.norm(self.goal-tip[:2]))
        if self.diagonal is None:
            axis=Rotation.from_quat(prev[10:14]).as_matrix()[:,0]
            self.diagonal=bool(axis[0]<-.5 and axis[1]<-.24)
        if not self.diagonal or gap<.155 or tip[2]<1.235:return row
        q=obs['joint_pos']
        lag=prev[7:10]-local
        risk=guard(q,lag,tip,gap,self.diagonal)
        self.risk=self.risk+1 if risk else 0
        if self.risk>=2 and not self.braking:self.braking=1
        if self.braking:
            self.recovered=self.recovered+1 if np.linalg.norm(lag)<.029 and q[64]>-1.45 else 0
            if self.recovered>=3:self.braking=self.recovered=0
        early=(q[60]<-.04 and q[64]<-.95 and tip[2]>1.28 and gap>.21)
        # Keep the pad on a fixed pivot while using the remaining distal pitch
        # to avoid the negative wrist limit. Retain the current grasp axis roll.
        if (self.scheme!='brake' and (early or self.braking) and
                self.deflected<.105 and np.linalg.norm(lag)<.092):
            delta=min(.011,.105-self.deflected)
            start=prev if self.braking else row
            mat,shift=pivot(start,delta)
            if self.braking:row[7:10]=prev[7:10]
            row[7:10]+=shift
            row[10:14]=Rotation.from_matrix(mat).as_quat()
            self.anchor.orientation=torch.tensor(mat[:2].copy().reshape(-1),dtype=torch.float32)
            self.deflected+=delta
        if self.braking:
            self.braking+=1
            row[16:]=0.
            # Release accumulating errors with a bounded change to the live
            # measured pose. A stationary command alone still loads the wrist.
            bound=np.array([.030,.020,.023])
            pos=local+np.clip(row[7:10]-local,-bound,bound)
            row[7:10]=prev[7:10]+np.clip(pos-prev[7:10],-.006,.006)
            if self.braking>32 or np.linalg.norm(lag)>.135:
                self._fail('loaded carry could not recover wrist clearance')
                return prev*np.r_[np.ones(16),np.zeros(4)]
        self.transfer_trace.append(dict(tick=self.diag,risk=risk,braking=int(self.braking),
               joints=np.array(q)[[60,64]].tolist(),lag=lag.tolist(),gap=gap,deflection=self.deflected))
        return row

"""Keep measured gripper roll near the expert estimate in free space.

The roll target is fitted from TRAIN. Feedback only rotates around the existing
shaft. In contact, keep the regular pressure controller and all grip checks.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from hybrid_wipe_v3 import LiveWipe as Base
from hybrid_wipe_v2 import _roll
from hybrid_wipe import _measured,_fresh

def trigger(quat,axis,target,threshold):
    heading=Rotation.from_quat(quat).as_matrix()[:,0]
    mismatch=abs(_roll(quat,target))
    return bool(heading@axis>.985 and threshold<mismatch<=1.65)

def update(q,measured,target):
    # Command-measurement lag and error relative to the desired contact
    # direction are two different quantities. Bound both independently.
    now=Rotation.from_quat(q)
    request=float(_roll(q,target))
    error=float(np.arctan2(measured[:,2]@target,measured[:,1]@target))
    lag=float((Rotation.from_matrix(measured).inv()*now).magnitude())
    if abs(error)<.12 or abs(error)>.73 or lag>.34:return q,None
    desired=np.clip(request+.32*error,-.21,.21)
    delta=float(np.clip(desired,-.020,.020))
    if abs(delta)<1e-5:return q,None
    return (now*Rotation.from_rotvec([delta,0.,0.])).as_quat(),dict(request=request,error=error,delta=delta,lag=lag)

class LiveWipe(Base):
    def __init__(self,*args,tracking=False,**kwargs):
        super().__init__(*args,prealign=True,**kwargs)
        fit=json.loads(Path('out/recheck/night-roll/fit.json').read_text())
        assert fit['usable_train']==103
        self.threshold=fit['quantiles_rad'][1]
        self.track_roll=tracking
        self.roll_adjustments=[]
    def _eligible(self,prev):
        return trigger(prev[10:14],self.axis,self.target,self.threshold)
    def _command(self,obs,prev,sample):
        was_turning=self.turning
        out=super()._command(obs,prev,sample)
        p=self.pressure
        if (not self.track_roll or self.turning or was_turning or p is None
                or self.sides is not None or self.failed is not None or self.done
                or p.phase not in ('lower','lift','settle')
                or not _fresh(sample) or not self.gate.retained()
                or abs(sample['angle']-p.load)>.030):return out
        tips,local,root,frame=_measured(obs)
        height=tips[1,2]-p.floor
        if height<.070 or height>.32 or np.linalg.norm(out[7:10]-local)>.068:return out
        measured=frame.T@(Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.])
        if measured[:,0]@self.axis<.94:return out
        q,adjust=update(out[10:14],measured,self.target)
        if adjust:
            out[10:14]=q
            self.roll_adjustments.append(dict(tick=self.diag,phase=p.phase,**adjust))
        return out

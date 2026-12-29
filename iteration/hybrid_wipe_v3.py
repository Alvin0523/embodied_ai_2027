"""Pre-contact wrist alignment with separate shaft and roll feedback.

The arm can settle short of the commanded shaft inclination at the top of
the chamber. Check the actual roll about that measured shaft while still
bounding tilt and the discrepancy between command and actual orientation.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from hybrid_wipe import _measured, _fresh, _Sides
from hybrid_wipe_v2 import LiveWipe as Original, _roll

def aligned(measured, requested, axis, jaw_axis):
    predicted = Rotation.from_quat(requested).as_matrix()
    tilt=float(np.arccos(np.clip(measured[:,0]@axis,-1,1)))
    roll=float(np.arctan2(measured[:,2]@jaw_axis,measured[:,1]@jaw_axis))
    remaining=_roll(requested,jaw_axis)
    lag=float((Rotation.from_matrix(measured).inv()*Rotation.from_matrix(predicted)).magnitude())
    return dict(tilt=tilt,roll=roll,remaining=remaining,lag=lag,
                eligible=bool(tilt<.32 and abs(roll)<.22 and abs(remaining)<.025 and lag<.395))

class AlignedSides(_Sides):
    """Hysteresis between the 10 mm drive cutoff and 14 mm settle envelope."""
    def align(self,t,p,local,target):
        delta=self.base_target-self.root[:2]
        gap=np.linalg.norm(delta)
        if gap<.010:self.braked=True
        if gap>=.014:self.braked=False
        if getattr(self,'braked',False) and t-self.stage<=600:
            self.v[:]=0.
            error=self.entry-p[:2]
            settled=(self.body_step<.002 and np.linalg.norm(error)<.013 and abs(p[2]-self.height)<.016)
            self.good=self.good+1 if settled else 0
            if self.good>=5:
                self.stage=t
                self.phase='approach'
                self.faces[-1].update(approach=t,residual=float(gap),tip_error=float(np.linalg.norm(error)))
                self.still=0
                self.side_load=self.gate.samples[-1]['angle']
                return target
            step=self.frame.T@np.r_[.18*error,.16*(self.height-p[2])]
            return target+np.clip(step,-self.rate,self.rate)
        return super().align(t,p,local,target)

    def start(self,t,p):
        self.braked=False
        return super().start(t,p)

class LiveWipe(Original):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.side_factory=AlignedSides
        self.shaft_log=[]
        self.steady=0

    def _turn(self,obs,prev,sample):
        cmd=super()._turn(obs,prev,sample)
        if not self.turning or self.failed is not None:return cmd
        tips,local,root,frame=_measured(obs)
        wrist=Rotation.from_quat(obs["eef_quat"][1]).as_matrix()*[1.,-1.,-1.]
        check=aligned(frame.T@wrist,prev[10:14],self.axis,self.target)
        pt=tips[1]
        clear=pt[2]-self.pressure.floor
        distance=np.linalg.norm(self.center-pt[:2])
        stable=bool(check["eligible"] and _fresh(sample) and self.gate.retained()
            and abs(sample["angle"]-self.start_load)<.030 and abs(self.target_z-pt[2])<.014
            and clear>.19 and distance<.012)
        self.shaft_log.append(dict(tick=self.diag,stable=stable,**check))
        self.steady=self.steady+1 if stable else 0
        if self.steady>=8:
            self.turning=False
            p=self.pressure
            p.last=p.initial=pt.copy()
            p.phase="lower"
            p.down=p.age
            p.touch=p.lift=p.clear=p.wall=p.wall_touch=None
            p.load=sample["angle"]
            p.press=p.still=p.good=p.missing=0
            self._stage("lower_after_measured_roll")
            self.events[-1].update(**check)
        return cmd

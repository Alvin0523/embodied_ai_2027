"""Use wrist deflection under load to check the final wall, before raising the arm."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_fingers import Retest


def response(samples,c,r):
    """Estimate bending relative to free motion before and after the press.

    Both reference medians and the complete interval must already have
    arrived. Losing any observation produces no request for another pass.
    """
    if c is None or r is None or not 32<=r-c<=96:return
    data=np.asarray(samples,dtype=float)
    if data.ndim!=2 or data.shape[1]!=4:return
    data=data[(data[:,0]>=c-48)&(data[:,0]<=r+44)]
    if len(data)!=(r-c+92)//4+1 or not np.isfinite(data).all():return
    t,angle,depth,safe=data.T
    if (t[0]!=c-48 or t[-1]!=r+44 or not np.all(np.diff(t)==4)
        or not np.all(safe==1) or np.any((depth<.135)|(depth>.36))):return
    angle=np.unwrap(angle)
    early=float(np.median(angle[t<=c-32]))
    late=float(np.median(angle[t>=r+28]))
    if abs(early-late)>.075:return
    mid=(t>=c-24)&(t<=r)
    reference=early+(late-early)*(t[mid]-c+40)/(r-c+76)
    residual=angle[mid]-reference
    bend=float(np.max(np.convolve(residual,np.ones(8)/8,mode='valid')))
    span=float(np.ptp(angle[(t>=c-24)&(t<=r+24)]))
    reach=float(depth[(t>=c)&(t<=r)].max())
    return dict(span=span,bend=bend,reach=reach,early=early,late=late,
                weak=bool(span<.003 or bend<.0015 or reach<.250))


class WristCheck(Retest):
    def needs_retest(self,f):
        return (f.get('deflection')or {}).get('weak',False)

    def prepare(self,obs,prev):
        self.shaft=None
        if self.faces and self.faces[-1]['face']=='y_pos':
            q=obs['eef_quat'][1]
            if np.isfinite(q).all() and .995<np.linalg.norm(q)<1.005:
                axis=Rotation.from_quat(q).as_matrix()[:,0]
                if np.hypot(axis[1],axis[2])>.7:
                    self.shaft=float(np.arctan2(axis[1],axis[2]))
        return super().prepare(obs,prev)

    def advance(self,t,p,local,target,sample):
        self._finger_tick=sample['tick']
        if self.faces and self.faces[-1]['face']=='y_pos' and self.phase in ('approach','contact','retreat'):
            f=self.faces[-1]
            if not f.get('prior_press'):
                if not hasattr(self,'shaft_window'):self.shaft_window=deque(maxlen=64)
                depth=float((p[:2]-self.origin[:2])@self.normal)
                safe=(self.shaft is not None and sample['fresh'] and sample['aligned']
                      and sample['state']=='held' and self.gate.retained() and not self.missing
                      and self.halt is None)
                self.shaft_window.append((t,self.shaft,depth,int(safe)))
                if (self.phase=='retreat' and f.get('reason')=='dwell' and
                    f.get('retreat')is not None and t==f['retreat']+44):
                    result=response(self.shaft_window,f.get('contact'),f['retreat'])
                    if result is not None:f.update(deflection=result)
        return super().advance(t,p,local,target,sample)


def bind(wipe):
    if getattr(wipe,'shaft_bound',False):return
    assert wipe.sides is None and not getattr(wipe,'finger_bound',False)
    base=wipe.side_factory
    assert base.confirm_plateau
    class Sensed(WristCheck,base):
        pass
    wipe.side_factory=Sensed
    wipe.shaft_bound=True

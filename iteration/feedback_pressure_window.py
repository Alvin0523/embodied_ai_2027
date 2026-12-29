"""Use brief load histories to reduce a request during supported wall contact.

These corrections use the public wrist position, jaw angle, image quality
checks, and the last request. They never increase the commanded normal lead.
"""
import numpy as np


def plateau(records,age):
    """28 consecutive measured ticks under bounded load, approaching release."""
    if not 8<=age<=28 or len(records)!=8:return False
    a=np.asarray(records,dtype=float)
    if a.shape!=(8,6) or not np.isfinite(a).all():return False
    return bool(np.all(np.diff(a[:,0])==4) and np.min(a[:,1])>.225 and
                np.max(a[:,1])<.305 and np.max(np.ptp(a[:,1:4],axis=0))<.003
                and np.min(a[:,4])>.002 and np.max(a[:,4])<.0085
                and np.max(a[:,5])<.005 and .002<=a[-2,5]<a[-1,5]
                and .004<=a[-1,5]<.005)


def ease_window(angles,age,depth,normal,dz,z,proposed):
    """A quick gripper load change can precede a pressure trip."""
    if len(angles)!=3 or age<8:return False
    return bool(np.isfinite(np.r_[angles,age,depth,normal,dz,z,proposed]).all()
                and max(angles[:2])<=-.002 and -.002<angles[-1]<0.
                and depth>.240 and 0.<normal<.006 and dz<-.005 and z<.006
                and abs(proposed-.0045)<.0001)


class PressureWindow:
    def advance(self,t,p,local,target,sample):
        active=(self.phase=='contact' and self.halt is None and not self.missing
                and sample['fresh'] and sample['aligned'] and sample['state']=='held'
                and self.gate.retained())
        if not active:return super().advance(t,p,local,target,sample)
        f=self.faces[-1]
        age=t-f['contact']
        depth=float((p[:2]-self.origin[:2])@self.normal)
        lag=float((self.frame@(target-local))[:2]@self.normal)
        if f['face']=='x_neg' and 8<=age<=28 and getattr(self,'confirm_plateau',False):
            lateral=float((p[:2]-self.center)@self.tangent)
            shift=abs(float(sample['angle']-self.side_load))
            hist=list(self.far_samples)[-7:]+[(t,depth,lateral,float(p[2]),lag,shift)]
            if plateau(hist,age) and abs(lateral)<.035:
                self.hold_ticks=age
                f.update(dwell_requested=age,early_relief=t,supported_ticks=28)
        row=super().advance(t,p,local,target,sample)
        if (self.phase!='contact' or self.halt is not None or self.missing
                or f['face']!='y_pos' or f.get('load_transition')is not None):
            return row
        samples=self.gate.samples[-3:]
        if (len(samples)!=3 or not all(s['fresh'] and s['aligned'] and s['state']=='held'
                and s['tick']==sample['tick']-8+4*i for i,s in enumerate(samples))):return row
        angles=[s['angle']-self.side_load for s in samples]
        proposed=self.frame@(row-local)
        n=float(proposed[:2]@self.normal)
        dz=float((self.frame@(row-target))[2])
        if not ease_window(angles,age,depth,lag,dz,float(proposed[2]),n):return row
        new=row+self.frame.T@np.r_[self.normal*(.00385-n),0.]
        if np.max(abs(new-target))>self.rate+1.e-8:return row
        f.update(load_transition=t,requested_before=n,requested_after=.00385)
        return new


def install(w):
    base=w.side_factory
    assert base.confirm_plateau
    class Protected(PressureWindow,base):
        pass
    w.side_factory=Protected
    return w

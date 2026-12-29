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


def soft_lead(history,contact,t,normal,lift,z_step,lead,height):
    """Limit a single near-wall request when vertical support drops suddenly.

    No estimate is made across a gap, a pitch excursion or a change in grasp.
    Inputs use metres, radians and the 50 Hz clock.
    """
    age=t-contact
    if not 0<=age<=24 or age%4:return False
    if not np.isfinite([normal,lift,z_step,lead,height]).all():return False
    if not (0.<normal<.0085 and .008<lift<.023 and z_step<=-.006
            and abs(lead-.0045)<.0001 and -.005<=height<0.):return False
    data=np.asarray(history,dtype=float)
    if data.ndim!=2 or data.shape[1]!=4:return False
    data=data[data[:,0]>=contact-32]
    if (not np.array_equal(data[:,0],np.arange(contact-32,t+1,4)) or
            not np.isfinite(data).all() or not np.all(data[:,3]==1)):return False
    _,angle,jaw,_=data.T
    return bool(-.004<jaw[-1]<-.0013 and np.ptp(jaw[-6:])>=.00028
                and abs(angle[-1]-np.median(angle[:5]))<=.0015)


def ease_once(w,t,p,local,target,row):
    if (w.phase!='contact' or w.halt is not None or w.missing or not w.faces
            or not w.gate.retained() or not hasattr(w,'support_trace')):return row
    f=w.faces[-1]
    if (f['face']!='y_pos' or f.get('prior_press') or f.get('initial_contact')is not None
         or f.get('contact')is None or f.get('load_transition')is not None):return row
    lag=w.frame@(target-local)
    move=w.frame@(row-target)
    lead=float((lag[:2]+move[:2])@w.normal)
    if not soft_lead(w.support_trace,f['contact'],t,float(lag[:2]@w.normal),
                     float(lag[2]),float(move[2]),lead,float(p[2]-w.height)):return row
    new=row+w.frame.T@np.r_[w.normal*(.00385-lead),0.]
    changed=w.frame@(new-local)
    if (not np.isfinite(new).all() or np.max(np.abs(new-target))>w.rate+1.e-8
            or not 0.<float(changed[:2]@w.normal)<lead
            or abs(changed[2]-lag[2]-move[2])>1.e-7):return row
    f.update(load_transition=t,requested_before=lead,requested_after=.00385,
             height_transition=float(move[2]))
    return new


class PressureWindow:
    far_only=False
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
        if (self.far_only or self.phase!='contact' or self.halt is not None or self.missing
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


def install(w,*,far_only=False):
    base=w.side_factory
    assert base.confirm_plateau
    class Protected(PressureWindow,base):
        pass
    Protected.far_only=far_only
    w.side_factory=Protected
    return w

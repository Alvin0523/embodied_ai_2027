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
                weak=bool(span<.003 or bend<.0015 or reach<.250),
                weak_bend=bool(span<.003 or bend<.0015))


def loaded_fingers(samples,c,r):
    """Test only whether an optional second press should be suppressed.

    The two joint differences are small in simulation. Use the same hand's
    unloaded baseline, independent of rotation drift. No missing frame may
    count as a stationary hold. This does not grant a grasp or a release.
    """
    if c is None or r is None or not 32<=r-c<=96:return None
    a=np.asarray(samples,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=5:return None
    end=min(r,c+48)
    a=a[(a[:,0]>=c-48)&(a[:,0]<=end)]
    if (len(a)!=(end-c+48)//4+1 or not np.isfinite(a).all()
            or not np.all(a[:,0]==np.arange(c-48,end+1,4))
            or not np.all(a[:,4]==1)):return None
    ref=np.median(a[:5,1:3],axis=0)
    post=a[12:]
    on=np.all(np.abs(post[:,1:3]-ref)>=[.000020,.000005],axis=1)
    for k in range(8,len(post)+1):
        run=post[k-8:k]
        if on[k-8:k].sum()>=7 and np.ptp(run[:,3])<=.002:
            return int(run[-1,0])
    return None


def unloading(history,c,r,rate):
    """Compare the end of a retained press with its first two release samples.

    The tracking error alone cannot distinguish a stiff wrist from a loaded
    pad. A veto needs concurrent independent finger motion and depression.
    A reversal only requests reevaluation after measured withdrawal.
    """
    if c is None or r is None or not 32<=r-c<=56 or not 0.<rate<.02:return
    a=np.asarray(history,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=6:return
    a=a[(a[:,0]>=c-48)&(a[:,0]<=r+44)]
    if (not np.array_equal(a[:,0],np.arange(c-48,r+45,4)) or
            not np.isfinite(a).all() or not np.all(a[:,-1]==1)):return
    t=a[:,0]
    z=a[:,1:3].copy()
    z[:,0]=np.unwrap(z[:,0])
    before=np.median(z[t<=c-32],axis=0)
    after=np.median(z[t>=r+28],axis=0)
    hold=(t>=c)&(t<=r)
    baseline=before+(after-before)*(t[hold,None]-c+40)/(r-c+76)
    bend,closure=(z[hold]-baseline).T
    loaded=a[(t>=r-8)&(t<=r),3:5].mean(0)
    released=a[(t>r)&(t<=r+8),3:5].mean(0)
    flex,lead=loaded-released
    grip=float(np.median(closure))
    onset,end=float(np.median(bend[:5])),float(np.median(bend[-5:]))
    return dict(grip=grip,flex=float(flex),lead=float(lead),onset=onset,end=end,
                supported=bool(grip<=-.00080 and flex>=.00028 and lead>=rate),
                reversal=bool(onset>.0005 and end<0.))


def shallow_bend(d):
    """Small movement of the wrist despite a short commanded approach."""
    return bool(d and d.get('span',1.)<.004 and d.get('reach',1.)<.256
                and d.get('bend',1.)<.0028 and d.get('reach',0.)>.220)


def stationary_window(history,retreat):
    """Require at least 28 consecutive ticks of measured support near the far face."""
    if retreat is None or len(history)<8:return None
    h=np.asarray(history,dtype=float)
    if h.ndim!=2 or h.shape[1]!=7:return None
    # Include the approach. The pad can bear load before the stop detector trips.
    for end in range(len(h),7,-1):
        a=h[end-8:end]
        if (0<=retreat-a[-1,0]<=24 and np.isfinite(a).all()
                and np.all(np.diff(a[:,0])==4) and np.all(a[:,6]==1)
                and np.min(a[:,1])>.218 and np.max(a[:,1])<.33
                and np.max(np.ptp(a[:,1:4],axis=0))<.0025
                and np.min(a[:,4])>.0015 and np.max(a[:,4])<.010
                and np.max(np.abs(a[:,5]))<.011):
            return int(a[-1,0])
    return None


def supported_exit(side,t,p,lag,sample):
    """Finish a verified far press after normal pressure withdrawal and clearance."""
    from feedback_fingers import held
    f=side.faces[-1]
    if (side.phase!='retreat' or f['face']!='x_neg' or f.get('reason')!='pressure limit'
            or f.get('clear')!=t or f.get('contact') is None or f.get('retreat') is None
            or f.get('prior_press') or not 0<t-f['retreat']<=260
            or f.get('retreat_distance',0.)<=.070 or side.good<6
            or side.missing or side.halt is not None or not held(side.gate)
            or sample['tick']!=side._finger_tick or not sample['fresh'] or not sample['aligned']
            or sample['state']!='held' or abs(sample['angle']-side.side_load)>=.012
            or abs(sample['angle']-side.load)>=.020 or not 0<=side.body_step<.002
            or np.linalg.norm(lag[:2])>=.006 or abs(lag[2])>=.020
            or not .135<(p[:2]-side.origin[:2])@side.normal<.205
            or abs((p[:2]-side.center)@side.tangent)>.028
            or abs(p[2]-side.height)>=.020 or p[2]-side.floor<=.060
            or not np.isfinite(np.r_[p,lag,sample['angle'],side.load,side.side_load]).all()):
        return False
    last=stationary_window(getattr(side,'far_load_samples',()),f['retreat'])
    if last is None:return False
    f.update(sustained_until=last,cleared_after_pressure=t)
    side.start(t,p)
    return side.phase=='align' and side.halt is None


def finger_load(history,c,r):
    """Median linkage excursion during a press relative to the two free windows."""
    if c is None or r is None or not 32<=r-c<=56:return None
    a=np.asarray(history,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=7:return None
    a=a[(a[:,0]>=c-48)&(a[:,0]<=r+44)]
    if (not np.array_equal(a[:,0],np.arange(c-48,r+45,4)) or
            not np.isfinite(a).all() or not np.all(a[:,-1]==1)):return None
    t=a[:,0]
    before=np.median(a[t<=c-32,1:-1],axis=0)
    after=np.median(a[t>=r+28,1:-1],axis=0)
    h=(t>=c)&(t<=r)
    bias=before+(after-before)*(t[h,None]-c+40)/(r-c+76)
    return float(np.median(np.max(np.abs(a[h,1:-1]-bias),axis=1)))


def possible_miss(f):
    """A weak wrist response alone cannot initiate a calibrated retry."""
    d=f.get('deflection')or{}
    cue=f.get('unloading')
    amp=f.get('finger_load')
    if (not d or not cue or cue.get('supported',True) or amp is None
            or not 0.<=amp<.0008 or f.get('link_support') is not None):return False
    return bool(d.get('weak_bend') or shallow_bend(d) or cue.get('reversal'))


def approach_reference(samples,t):
    """Estimate the normal bias in this arm posture before the initial pass."""
    a=np.asarray(samples,dtype=np.float64)
    if (a.shape!=(4,3) or not np.isfinite(a).all() or not np.all(a[:,2]==1)
            or not np.array_equal(a[:,0],np.arange(t-12,t+1,4))
            or np.max(np.abs(a[:,1]))>=.006 or np.ptp(a[:,1])>=.0035):return None
    lead=float(np.median(a[:,1]))
    return lead if .0025<lead<.0042 else None


def released_transient(samples,now,retreat,age,baseline,reference):
    """Check for brief compression that reversed during full withdrawal.

    Measured negative jaw excursions can return to the original unloaded
    aperture. Persistent load changes, a positive slip, a supported hold,
    missing observations or an unknown free-space wrist bias veto a retry.
    Clearance and body motion are checked by the caller before alignment.
    """
    if (reference is None or not .0025<reference<.0042 or not 0<=age<28
            or age%4 or not 24<=now-retreat<=260 or (now-retreat)%4
            or not np.isfinite(baseline)):return False
    n=1+(now-retreat)//4
    if len(samples)<n:return False
    window=samples[-n:]
    if not all(x.get('fresh') and x.get('aligned') and x.get('state')=='held'
               and x.get('detection') is not None for x in window):return False
    a=np.array([[x.get('tick',np.nan),x.get('angle',np.nan)] for x in window],float)
    if (not np.isfinite(a).all() or not np.all(np.diff(a[:,0])==4)
            or not np.all((a[:,1]>.85)&(a[:,1]<1.665))):return False
    delta=a[:,1]-baseline
    return bool(-.008<delta[0]<-.005 and np.max(np.abs(delta))<.009
                and np.ptp(delta[-6:])<.00035 and np.max(np.abs(delta[-6:]))<.0015)


def quiet_press(f,history,samples):
    """Look for a retained but unloaded sponge during a full final press.

    Compare wrist image displacement and area to the free approach, and
    finger linkage strain to both the approach and the withdrawn hand.
    Call once, 44 ticks after the original retreat, with completed windows.
    """
    ref=f.get('initial_offset')
    d=f.get('deflection')or{}
    u=f.get('unloading')or{}
    c,r=f.get('contact'),f.get('retreat')
    if (f.get('face')!='y_pos' or f.get('reason')!='dwell' or f.get('prior_press')
            or ref is None or not .0025<ref<.0042 or f.get('link_support') is not None
            or not d or not u or u.get('supported',True)
            or not 0.<=d.get('span',1.)<.004 or not -.01<u.get('end',1.)<.002
            or c is None or r is None or not 32<=r-c<=56 or (r-c)%4):return False
    n=(r+44-c+40)//4+1
    if len(history)<n or len(samples)<n:return False
    a=np.asarray(list(history)[-n:],float)
    newest=samples[-n:]
    if (a.shape!=(n,7) or not np.isfinite(a).all() or not np.all(a[:,-1]==1)
            or not np.array_equal(a[:,0],np.arange(c-40,r+45,4))
            or not all(x.get('fresh') and x.get('aligned') and x.get('state')=='held'
                       and x.get('detection') is not None for x in newest)):return False
    b=np.array([[x.get('tick',np.nan),*x['detection']] for x in newest],float)
    if (b.shape!=(n,4) or not np.isfinite(b).all() or not (b[:,3]>0).all()
            or not np.all(np.diff(b[:,0])==4)):return False
    t=a[:,0]
    early=t<=c-28
    during=(t>=c)&(t<=r)
    late=(t>=r+8)&(t<=r+24)
    marker=np.median(b[during,2:],axis=0)-np.median(b[early,2:],axis=0)
    joint=np.column_stack((a[:,1]-a[:,5],a[:,3]+a[:,4]))
    bias=(np.median(joint[early],axis=0)+np.median(joint[late],axis=0))*.5
    flex=np.median(joint[during],axis=0)-bias
    return bool(np.all(np.abs(marker)<[.5,15.]) and np.all(np.abs(flex)<[.000012,.000004]))


def clearance_reference(f,elapsed,body_step,xy_lag,withdrawn):
    """An independent free-space reference while returning to wiping height."""
    first=f.get('prior_press') or {}
    if (f.get('initial_offset') is not None or first.get('reason')!='dwell'
            or not f.get('weak_contact') or f.get('link_support') is not None
            or f.get('retry_align') is None or not 52<=elapsed<=64
            or not 0.<=body_step<.001 or not 0.<=xy_lag<.006
            or not .070<withdrawn<.174):return None
    samples=f.get('settling',[])[-4:]
    if len(samples)!=4:return None
    t=f['retry_align']+elapsed
    a=np.asarray([[s['t'],s['dz'],s['normal'],s['motion']] for s in samples],float)
    if (not np.all(np.isfinite(a)) or not np.array_equal(a[:,0],np.arange(t-12,t+1,4))
            or not np.all((a[:,1]>-.001)&(a[:,1]<.009))
            or a[-1,1]>=a[0,1] or abs(a[-1,1])>.004
            or np.any(np.abs(a[:,3])>=.00030) or np.ptp(a[:,2])>=.00035
            or not np.all((a[:,2]>.0025)&(a[:,2]<.004))):return None
    return float(np.median(a[:,2]))


def steady_reference(f,body_step,xy_lag,withdrawn):
    """Only interpret a stable residual in fully unloaded space.

    Preserve all contact and grip limits. After at least 80 ticks of settling,
    compare the motionless arm to its own pre-approach reading. No approach
    without a valid reference and either a weak press or a verified return
    to the free jaw aperture following a short pressure withdrawal.
    """
    prior=f.get('prior_press')or{}
    ref=f.get('initial_offset')
    verified=((prior.get('reason')=='dwell' and f.get('weak_contact')) or
              (prior.get('reason')=='pressure limit' and f.get('load_returned')))
    if (not verified or ref is None
            or not .0025<ref<.0042 or not 0<=body_step<.001 or not 0<=xy_lag<.006
            or not .070<withdrawn<.174 or f.get('retry_align') is None):return False
    samples=f.get('settling',[])[-5:]
    if len(samples)!=5:return False
    t=samples[-1]['t']
    if not 80<=t-f['retry_align']<=116:return False
    measured=f.get('clearance_reference_at')
    if measured is not None and t-measured<24:return False
    a=np.array([[x['t'],x['dz'],x['normal'],x['motion']]for x in samples],float)
    return bool(np.isfinite(a).all() and np.array_equal(a[:,0],np.arange(t-16,t+1,4))
        and np.max(np.abs(a[:,1]))<.0015 and np.max(np.abs(a[:,3]))<.00020
        and np.all((a[:,2]>.0025)&(a[:,2]<.004))
        and np.ptp(a[:,2])<.00035 and abs(float(np.median(a[:,2]))-ref)<.0006)


def align_unload(f,elapsed,body_step,xy_lead,remaining):
    """Shorten the forward lead only after the original unload and descent.

    A position correction can exactly cancel the tracking correction, pinning
    the normal lead just above the approach limit. Do not relax that limit.
    """
    d=(f.get('prior_press') or {}).get('deflection') or {}
    very_weak=d.get('span',1.)<.001 and d.get('bend',1.)<.0008
    after_limit=(f.get('prior_press') or {}).get('reason')=='pressure limit'
    if (not 56<=elapsed<=100 or not (after_limit or very_weak or shallow_bend(d)) or
            f.get('link_support') is not None or not 0<=body_step<.002 or
            not (0.<remaining<=.0025) or not np.isfinite(xy_lead)):
        return 0.
    samples=f.get('settling',[])[-3:]
    if len(samples)!=3:return 0.
    t=samples[-1]['t']
    if not all(a['t']==t-8+4*i and .003<a['normal']<.005 and
               abs(a['motion'])<.00035 and abs(a['dz'])<.004
               for i,a in enumerate(samples)):return 0.
    # Do not pull the hand more than 0.75 mm in one update or add any
    # forward command. The original vertical, lateral and rate limits apply.
    normal=samples[-1]['normal']
    return float(max(0.,min(.00075,remaining,xy_lead+.00075,
                             normal+xy_lead-.0024)))


class WristCheck(Retest):
    def verify_far_support(self):
        # The dedicated check has no effect on the subsequent wall's
        # free-space alignment, reference acquisition or retry criterion.
        return (getattr(self,'supported_clearance',False) or
                getattr(self,'settle_entry',False))

    def retry_cleared(self,t,p,lag,sample):
        """Use one new approach after an interrupted press and a full withdrawal.

        At this point the standard controller has seen six consecutive
        clearance readings with an XY tracking error below 6 mm. The common
        re-entry code also checks the wrist, jaw, floor and lateral bounds.
        No commanded force, speed or pressure threshold is increased.
        """
        if (self.verify_far_support() and self.faces and
                self.faces[-1]['face']=='x_neg'):
            return supported_exit(self,t,p,lag,sample)
        if (not getattr(self,'retry_after_pressure',False) or self.phase!='retreat'
                or self.halt is not None or self.missing or not self.faces):return False
        f=self.faces[-1]
        if (f['face']!='y_pos' or f.get('reason')!='pressure limit'
                or f.get('contact')is None or f.get('retreat')is None
                or f.get('prior_press') or f.get('rearm_limit') is not None
                or f.get('clear')!=t or not 0<=f['retreat']-f['contact']<32
                or not 0<t-f['retreat']<=260 or not .218<f.get('depth',0.)<.33
                or self.good<6 or self.body_step>=.002 or not sample['fresh']
                or not sample['aligned'] or sample['state']!='held'
                or sample['tick']!=self._finger_tick or not self.gate.retained()
                or not np.isfinite(np.r_[p,lag,self.body_step,sample['angle'],self.load]).all()
                or np.linalg.norm(lag[:2])>=.006 or abs(lag[2])>=.020
                or abs(self.load-sample['angle'])>=.022):return False
        if getattr(self,'touch_feedback',False):
            if not released_transient(self.gate.samples,t,f['retreat'],f['retreat']-f['contact'],
                                      self.side_load,f.get('initial_offset')):return False
            f['load_returned']=True
        f['rearm_limit']=t
        self.start(t,p)
        return self.phase=='align' and self.halt is None and bool(f.get('prior_press'))

    def start(self,t,p):
        # Keep the first pass on its original code path. Only after Retest
        # has confirmed a normal, unloaded retreat may we align a second pass.
        super().start(t,p)
        if self.phase!='approach' or not self.faces[-1].get('prior_press'):return
        f=self.faces[-1]
        self.retry_begin=t
        self.retry_original_height=self.height+.008
        self.retry_position=np.asarray(p[:2]).copy()
        self.retry_previous=p[:2].copy()
        self.retry_last_tick=t
        self.phase='align'
        self.retry_align=True
        self.entry=self.retry_position.copy()
        self.stage=t
        self.good=0
        f.update(approach=None,retry_align=t,settling=[])
        self.far_samples.clear()

    def turn(self,a,sample):
        # Keep commanded orientation unchanged during this short, unloaded
        # vertical adjustment. The initial alignment still uses ordinary IK.
        if getattr(self,'retry_align',False):return a
        return super().turn(a,sample)

    def align(self,t,p,local,target):
        if not getattr(self,'retry_align',False):return super().align(t,p,local,target)
        from feedback_fingers import held
        f=self.faces[-1]
        sample=self.gate.samples[-1]
        gap=self.retry_position-p[:2]
        depth=float((p[:2]-self.origin[:2])@self.normal)
        lag=self.frame@(target-local)
        normal=float(lag[:2]@self.normal)
        motion=float((p[:2]-self.retry_previous)@self.normal)
        dz=float(self.height-p[2])
        valid=bool(held(self.gate) and sample['tick']==self._finger_tick
            and abs(sample['angle']-self.side_load)<.008
            and .142<depth<.205 and p[2]-self.floor>.10
            and np.linalg.norm(gap)<.014 and abs((p[:2]-self.center)@self.tangent)<.023
            and np.linalg.norm(lag[:2])<.012 and abs(normal)<.009
            and np.isfinite(np.r_[lag,dz,target,local,p,self.side_load,motion]).all())
        if not valid:
            self.stop(t,'retry clearance or load changed')
            return target
        stable=bool(t==self.retry_last_tick+4 and abs(dz)<.008 and abs(normal)<=.003
                    and -.00025<=motion<=.00065 and self.body_step<.002)
        self.retry_previous=p[:2].copy()
        self.retry_last_tick=t
        f['settling'].append(dict(t=t,dz=dz,motion=motion,normal=normal,ready=0))
        if getattr(self,'calibrated_retry',False) and not stable:
            xy_lag=float(np.linalg.norm(lag[:2]))
            withdrawn=float((self.back-p[:2])@self.normal)
            if getattr(self,'local_reference',False):
                ref=clearance_reference(f,t-self.retry_begin,self.body_step,xy_lag,withdrawn)
                if ref is not None:
                    f.update(initial_offset=ref,clearance_reference_at=t)
            if steady_reference(f,self.body_step,xy_lag,withdrawn):
                stable=True
                f['settling'][-1]['matched_reference']=True
        self.good=self.good+1 if stable else 0
        f['settling'][-1]['ready']=self.good
        if self.good>=2:
            self.phase='approach'
            self.retry_align=False
            self.still=self.good=0
            self.side_load=sample['angle']
            f['approach']=t
            # Keep the original re-entry timer running through alignment.
            return target
        if t-self.retry_begin>=120:
            # No confirmed second approach. If still clear and settled after
            # the first press, take its normal exit, else retain the stop.
            prior=f['prior_press']
            if ((self.back-p[:2])@self.normal>.070 and np.linalg.norm(lag[:2])<.006
                  and abs(dz)<.020 and self.body_step<.002 and abs(motion)<.00065):
                f.update(prior)
                f['retry_abandoned']=t
                self.height=self.retry_original_height
                self.retry_align=False
                if prior.get('reason')=='pressure limit':
                    self.stop(t,'pressure limit')
                else:
                    self.start(t,p)
            else:self.stop(t,'retry alignment timeout')
            return target
        # Use the same vertical correction rate as normal alignment. Keep
        # the base still and track the location of the cleared wrist.
        xy=.18*gap
        if abs(normal)>.003:
            xy-=self.normal*np.clip(normal,-.001,.001)
        if (getattr(self,'settle_retry',False) or
                (f.get('prior_press')or{}).get('reason')=='pressure limit'):
            used=f.get('lead_reduction',0.)
            adjust=align_unload(f,t-self.retry_begin,self.body_step,float(xy@self.normal),.0025-used)
            if adjust>1.e-8:
                xy-=self.normal*adjust
                f['lead_reduction']=used+adjust
                f['settling'][-1]['unload_request']=adjust
        dz_step=np.clip(.16*dz,-.003,.003)
        if abs(lag[2])>=.040 and lag[2]*dz_step>0:dz_step=0.
        delta=self.frame.T@np.r_[xy,dz_step]
        return target+np.clip(delta,-self.rate,self.rate)

    def needs_retest(self,f):
        # A well-loaded sponge can stop short when the base is closer to
        # the wall. Reaching a global depth alone does not identify force.
        if getattr(self,'link_check',False) and f.get('link_support') is not None:return False
        if getattr(self,'calibrated_retry',False):
            f['weak_contact']=possible_miss(f) or bool(f.get('quiet_press'))
            if f['weak_contact'] and getattr(self,'settle_entry',False):
                # Persistent bending and a concurrent release of the finger
                # linkage corroborate contact even with little jaw travel.
                z=f['unloading']
                if (min(z['onset'],z['end'])>=.001 and
                        z['flex']>=.00028 and z['lead']>=self.rate):
                    f['support_on_release']=True
                    return False
            return f['weak_contact']
        key='weak_bend' if getattr(self,'load_only',False) else 'weak'
        weak=((getattr(self,'settle_retry',False) and shallow_bend(f.get('deflection')))
              or (f.get('deflection')or {}).get(key,False))
        if not getattr(self,'verify_unload',False):return weak
        cue=f.get('unloading') or {}
        # Unloading can corroborate a small, steady bend. A strong initial
        # bend that subsequently reverses can still mean contact was lost.
        if weak:return not cue.get('supported',False)
        return cue.get('reversal',False)

    def prepare(self,obs,prev):
        self.shaft=None
        self.linkage=None
        self.unloaded=None
        self.finger_pos=None
        if self.faces and self.faces[-1]['face']=='y_pos':
            if getattr(self,'link_check',False):
                joints=np.asarray(obs['joint_pos'],dtype=np.float64)
                if joints.shape==(77,):
                    self.linkage=(joints[69]-joints[76],joints[71]+joints[75])
                    if getattr(self,'calibrated_retry',False):
                        self.finger_pos=joints[[69,70,71,75,76]]
                    if getattr(self,'verify_unload',False) or getattr(self,'calibrated_retry',False):
                        self.unloaded=(joints[69],joints[70]-joints[71],prev[7:10].copy())
            q=obs['eef_quat'][1]
            if np.isfinite(q).all() and .995<np.linalg.norm(q)<1.005:
                axis=Rotation.from_quat(q).as_matrix()[:,0]
                if np.hypot(axis[1],axis[2])>.7:
                    self.shaft=float(np.arctan2(axis[1],axis[2]))
        return super().prepare(obs,prev)

    def advance(self,t,p,local,target,sample):
        self._finger_tick=sample['tick']
        if (self.verify_far_support() and self.faces and
                self.faces[-1]['face']=='x_neg' and self.phase in ('approach','contact')):
            if not hasattr(self,'far_load_samples'):self.far_load_samples=deque(maxlen=24)
            valid=bool(sample['fresh'] and sample['aligned'] and sample['state']=='held'
                       and self.gate.retained() and self.halt is None and not self.missing)
            depth=float((p[:2]-self.origin[:2])@self.normal)
            lateral=float((p[:2]-self.center)@self.tangent)
            lead=float((self.frame@(target-local))[:2]@self.normal)
            self.far_load_samples.append((t,depth,lateral,float(p[2]),lead,
                                          sample['angle']-self.side_load,int(valid)))
        calibrated=getattr(self,'calibrated_retry',False)
        if (calibrated and self.phase=='align' and self.faces and
                self.faces[-1]['face']=='y_pos' and not self.faces[-1].get('prior_press')):
            if not hasattr(self,'offsets'):self.offsets=deque(maxlen=4)
            safe=bool(sample['fresh'] and sample['aligned'] and sample['state']=='held'
                      and self.gate.retained() and not self.missing and self.halt is None)
            normal=float((self.frame@(target-local))[:2]@self.normal)
            self.offsets.append((t,normal,int(safe)))
        if self.faces and self.faces[-1]['face']=='y_pos' and self.phase in ('approach','contact','retreat'):
            f=self.faces[-1]
            if not f.get('prior_press'):
                if not hasattr(self,'shaft_window'):self.shaft_window=deque(maxlen=64)
                depth=float((p[:2]-self.origin[:2])@self.normal)
                safe=(self.shaft is not None and sample['fresh'] and sample['aligned']
                      and sample['state']=='held' and self.gate.retained() and not self.missing
                      and self.halt is None)
                self.shaft_window.append((t,self.shaft,depth,int(safe)))
                if calibrated:
                    if not hasattr(self,'finger_window'):self.finger_window=deque(maxlen=64)
                    if self.finger_pos is not None:
                        self.finger_window.append((t,*self.finger_pos,int(safe)))
                if calibrated or getattr(self,'verify_unload',False):
                    if not hasattr(self,'unload_window'):self.unload_window=deque(maxlen=64)
                    if self.unloaded is not None:
                        closure,flex,accepted=self.unloaded
                        lag=float((self.frame@(accepted-local))[:2]@self.normal)
                        self.unload_window.append((t,self.shaft,closure,flex,lag,int(safe)))
                if getattr(self,'soft_contact',False):
                    if not hasattr(self,'support_trace'):self.support_trace=deque(maxlen=16)
                    self.support_trace.append((t,self.shaft,sample['angle']-self.side_load,int(safe)))
                if getattr(self,'link_check',False):
                    if not hasattr(self,'link_window'):self.link_window=deque(maxlen=64)
                    pair=self.linkage if self.linkage is not None else (np.nan,np.nan)
                    self.link_window.append((t,*pair,float(p[1]),int(safe)))
                if (self.phase=='retreat' and f.get('reason')=='dwell' and
                    f.get('retreat')is not None and t==f['retreat']+44):
                    result=response(self.shaft_window,f.get('contact'),f['retreat'])
                    if result is not None:
                        f.update(deflection=result)
                        if calibrated:
                            f['finger_load']=finger_load(self.finger_window,f.get('contact'),f['retreat'])
                        if calibrated or getattr(self,'verify_unload',False):
                            cue=unloading(self.unload_window,f.get('contact'),f['retreat'],self.rate)
                            if cue is not None:f['unloading']=cue
                        if getattr(self,'link_check',False):
                            f['link_support']=loaded_fingers(self.link_window,f.get('contact'),f['retreat'])
                            f['avoided_retry']=bool(f['link_support'] is not None and result['weak_bend'])
                            if calibrated and getattr(self,'touch_feedback',False):
                                f['quiet_press']=quiet_press(f,self.finger_window,self.gate.samples)
        row=super().advance(t,p,local,target,sample)
        if (calibrated and self.phase=='approach' and self.faces and
                self.faces[-1]['face']=='y_pos' and self.faces[-1].get('approach')==t
                and not self.faces[-1].get('prior_press')):
            self.faces[-1]['initial_offset']=approach_reference(getattr(self,'offsets',()),t)
        if getattr(self,'soft_contact',False):
            from feedback_pressure_window import ease_once
            return ease_once(self,t,p,local,target,row)
        return row


def bind(wipe,*,final_support=False):
    if getattr(wipe,'shaft_bound',False):return
    assert wipe.sides is None and not getattr(wipe,'finger_bound',False)
    base=wipe.side_factory
    assert base.confirm_plateau
    if getattr(base,'motion_check',False):
        from feedback_fingers import FingerCheck
        # WristCheck owns re-entry. FingerCheck may reject a moving hold,
        # without supplying an independent trigger for a second pass.
        class Sensed(WristCheck,FingerCheck,base):
            pass
    else:
        class Sensed(WristCheck,base):
            pass
    if final_support:
        # Set the flags only on this session's subclass. They act after
        # a normal dwell and do not authorize contact or release.
        Sensed.load_only=True
        Sensed.link_check=True
        Sensed.local_reference=True
    wipe.side_factory=Sensed
    wipe.shaft_bound=True

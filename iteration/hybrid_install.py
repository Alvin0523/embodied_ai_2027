"""Installation after a live, visually confirmed replacement pickup.

No episode prefix or privileged state. The moving target is the empty fixture
remembered from the original grip. Statistics describe the TRAIN distribution
of loaded approach heights, lowering rates and supported release.
"""
from collections import deque
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from hybrid_wipe import _measured
from frontier_replace import turn

def _cap(vec,limit):
    return vec*min(1.,limit/(1e-9+np.linalg.norm(vec)))

def _rot(a):
    return Rotation.from_quat(a[10:14]).as_matrix()

def supported(profile,tip,prior,d,peak,lag,g):
    return (prior is not None and 1.<g<1.665 and np.linalg.norm(d[:2])<=.025
            and peak-tip[2]>=profile['min_fall'] and profile['min_above']<=-d[2]<=profile['max_above']+profile['lower_step']
            and np.linalg.norm(tip-prior)<=profile['max_step'] and lag>=2*profile['lower_step'])

def stable_fixture(rows,above,fall,p):
    """Only consider a descent stalled at the estimated height, centred and loaded."""
    if len(rows)<12 or not (fall>=p['min_fall'] and abs(above-p['above'])<.002):
        return False
    r=rows[-12:]
    if any(x['phase']!='lower' for x in r):return False
    v=np.array([[x['tick'],*x['tip'],x['grip'],x['lag'],x['xy'],x['error']]for x in r])
    if v.shape!=(12,8) or not np.isfinite(v).all():return False
    t,x,y,z,g,lag,xy,err=v.T
    return bool(np.all(np.diff(t)==4) and max(xy)<.012 and max(err)<.042 and
                np.linalg.norm(np.ptp(v[:,1:4],axis=0))<.0016 and
                min(g)>1.3 and max(g)<1.64 and np.ptp(g)<.006 and
                min(lag)>-.021 and max(lag)<.028 and np.ptp(lag)<.004)

class ContactProbe:
    """One low-rate axial approach on a stationary, centred, still-loaded hand.

    This only modifies the desired height. No release, support or seating
    decision can be made by the probe.
    """
    def __init__(self):
        self.start=None
        self.initial=None
        self.used=0.
        self.grasp=None
        self.finished=False

    def step(self,history,measurements,p,above,fall,tip):
        if self.finished:return
        cur=history[-1]
        t,lag,g=cur['tick'],cur['lag'],cur['grip']
        # Require three current estimates of the in-hand object's centre.
        recent=measurements[-3:]
        if len(recent)!=3 or not all(x['phase']=='lower' and x['tick']==t-8+i*4
                                      for i,x in enumerate(recent)):
            if self.start is not None:self.finished=True
            return
        residual=np.array([np.subtract(x['estimated'][:2],x['target'][:2]) for x in recent])
        vals=np.r_[above,fall,lag,g,cur['xy'],cur['error'],tip,residual.ravel()]
        if (not np.isfinite(vals).all() or np.linalg.norm(residual,axis=1).max()>.012
            or not (cur['xy']<.012 and .003<above<.022 and 1.3<g<1.64 and
                    -.021<lag<.038 and cur['error']<.057)):
            if self.start is not None:self.finished=True
            return
        if self.start is None:
            if not stable_fixture(history,above,fall,p):return
            self.start=t
            self.initial=np.array(tip,copy=True)
            self.grasp=g
        if (not 0<=t-self.start<=192 or self.used>=.056 or abs(g-self.grasp)>.012 or
            np.linalg.norm(tip-self.initial)>.009):
            self.finished=True
            return
        step=p['lower_step']
        dz=min(.0015,.1*step,.056-self.used,2*step+.001-lag)
        if dz<=1e-7:
            self.finished=True
            return
        self.used+=float(dz)
        return float(dz)


def edge_support(records,above):
    """Gate lateral anti-windup on a loaded, slow descent just off centre."""
    if len(records)<3 or not .027<above<.064:return False
    recent=records[-3:]
    a=recent[-1]
    if not all(x['phase']=='lower' and x['tick']==a['tick']-8+4*i and
              .025<x['xy'] and x['lag']>.040 for i,x in enumerate(recent)):return False
    return bool(a['xy']<=.035 and a['lag']<.091 and 1.2<a['grip']<1.665
                and np.linalg.norm(np.subtract(a['tip'],recent[-2]['tip']))<.0052)


def unwind_tip(prior,proposed,tip):
    """Bound requested load at the measured tip without forcing a release."""
    lead=prior[:2]-tip[:2]
    distance=float(np.linalg.norm(lead))
    if distance>.030:
        # Do not chase the fixture sideways with a spring already loaded.
        lead-=_cap(lead,min(.002,distance-.030))
    else:
        move=_cap(proposed[:2]-prior[:2],.002)
        lead=_cap(lead+move,.030)
    # Keep a little more than the fitted support lag. Remove at most 2 mm at
    # a time and do not drive farther down than the original request.
    dz=float(np.clip(tip[2]-.035-prior[2],-.002,.002))
    z=max(proposed[2],prior[2]+dz)
    return np.r_[tip[:2]+lead,z]


def raised_drift(log,elapsed):
    """Only while the hand is well above the fixture and the fingers are open."""
    if elapsed<136 or len(log)<12:return False
    a=np.asarray(list(log)[-12:],dtype=float)
    if a.shape!=(12,6) or not np.isfinite(a).all():return False
    dt,up,d,g,lag,err=a.T
    return bool(np.all(np.diff(dt)==4) and dt[-1]==elapsed
                and min(up)>.090 and max(up)<.178 and min(d)>.045 and max(d)<.088
                and np.max(abs(g))<.002 and np.max(abs(lag))<.032 and max(err)<.046)

def rebase_step(issued,opened,offset,remaining):
    """Follow the measured world point after mobile-base drift in free space."""
    before=issued[:2].copy()
    if not np.isfinite(np.r_[issued,opened,offset,remaining]).all():
        raise ValueError('invalid clearance correction')
    # Nominal 25 mm clamp can saturate during base motion. Advance the clamp
    # only by the measured outstanding error, capped by 2.5 mm each cycle.
    amount=float(min(.0025,max(0.,remaining)))
    requested=_cap(.15*offset[:2],amount)
    limit=.025+.050
    dest=np.clip(before+requested,opened-limit,opened+limit)
    step=_cap(dest-before,amount)
    # Moving may start beyond the old clamp. Never jump back to it.
    return before+step

def open_stalled(log,elapsed):
    """The measured hand is not rising despite persistent lift tracking error."""
    if elapsed<520 or elapsed>940 or len(log)!=21:return False
    a=np.asarray(log,dtype=float)
    if a.shape!=(21,6)or not np.isfinite(a).all():return False
    dt,up,d,g,lag,err=a.T
    return bool(np.all(np.diff(dt)==4) and dt[-1]==elapsed
                and -.045<up[-1]<.066 and np.ptp(up)<.0015 and max(d)<.043
                and min(g)>.003 and max(g)<.09
                and min(lag)>-.023 and max(lag)<-.012 and max(err)<.05)


def early_reload(samples,dt,had_open,tilt,wrist_lead):
    """Detect a finger picking up load again during the first second of lift.

    The wrist should have begun lifting after opening. A depressed tip,
    increasing jaw load and sustained height error can indicate a hooked
    finger. Reduce the stored lift request while keeping both fingers open.
    """
    if dt not in (52,56) or not had_open or len(samples)<4:return False
    w=np.asarray(list(samples)[-4:],dtype=float)
    if (w.shape!=(4,6) or not np.isfinite(w).all() or
            not np.isfinite([tilt,wrist_lead]).all() or
            not np.array_equal(w[:,0],np.arange(dt-12,dt+1,4))):return False
    _,up,radius,g,lag,error=w[-3:].T
    return bool(.0<tilt<.12 and .008<wrist_lead<.04 and
                -.045<up[-1]<-.015 and -.0008<up[-1]-w[0,1]<.004
                and max(radius)<.043 and min(g)>.003 and max(g)<.030
                and min(lag)>-.025 and max(lag)<-.010 and max(error)<.05)


class ReleaseLoad:
    """Estimate a second finger load after a supported release from public feedback.

    The fit in feedback_unload_fit.py uses 255 development withdrawals. Evaluate
    once, after three intervals of already commanded opening. Only a reduction
    in the current horizontal request is allowed, while the jaw is opening.
    """
    mean=np.array([
        13.6622395809,32.95586952703,1.59317511203,27.20277235091,16.19445177006,
        0.2871044192,15.22173976794,-18.11798888849,11.61764161503,12.1466978975,
        20.34802024485,59.06844701928,5.83625498094,8.78412253906,0.88366182829,
        -0.4520236548,-8.27054137802,2.93385578404])
    sd=np.array([
        7.6618276938,2.11374000819,0.03451467238,18.98653372316,11.43250008977,
        0.24637531447,7.68534361722,8.20812324382,6.16006385171,8.93532611692,
        17.25294099702,41.72641319642,9.04341677791,15.8753434709,0.18031572592,
        0.09186022138,3.33233401396,3.51286185757])
    coef=np.array([
        -2.74763405713,0.22557269297,-0.07922426495,0.23233966959,0.36828393871,
        0.4134085095,0.29701146628,-0.4895416741,-0.41292629358,0.28848036067,
        0.50150248354,0.45807310145,0.38508749535,0.0079740878,-0.29291216095,
        -0.1717556364,0.52035046711,0.25342789566,-0.08935104468])

    @classmethod
    def probability(cls,rows):
        if len(rows)!=4:return
        a,b,c,d=rows
        if not (a['phase']=='lower' and all(row['phase']=='open' for row in rows[1:])
                and [r['tick']-a['tick'] for r in rows]==[0,4,8,12]):return
        w,t=np.array(d['open_lead'])*1e3
        wa,ta=np.array(a['open_lead'])*1e3
        norm=np.linalg.norm
        shift=(np.asarray(d['tip'])-a['tip'])*1e3
        rad=norm(shift[:2])
        before=(np.asarray(c['tip'])-a['tip'])*1e3
        unit=shift[:2]/max(1.,rad)
        x=np.array([a['xy']*1e3,a['lag']*1e3,a['grip'],norm(ta),norm(wa),
                    d['grip'],d['lag']*1e3,shift[2],rad,norm(w),norm(t),
                    d['open_angle']*1e3,w@unit,t@unit,b['grip']-d['grip'],
                    d['grip']-c['grip'],shift[2]-before[2],rad-norm(before[:2])])
        if not np.isfinite(x).all():return
        z=cls.coef[0]+cls.coef[1:]@np.clip((x-cls.mean)/cls.sd,-4.,4.)
        return float(1./(1.+np.exp(-z)))

    @classmethod
    def reduce(cls,rows,elapsed,wrist,tcp,remaining):
        if elapsed not in (12,16,20):return
        history=rows[-(elapsed//4+1):]
        if len(history)!=elapsed//4+1:return
        a,d=history[0],history[-1]
        if elapsed==12:
            p=cls.probability(history)
            if p is None:return
            d['reload_risk']=p
            if p<.65 or not .01<d['grip']<.95 or history[-2]['grip']-d['grip']<=.08:return
        else:
            # Never restart after an interrupted opening, sign reversal or slip.
            prev=history[-2]
            if (not prev.get('open_damping') or prev['tick']+4!=d['tick']
                or not .001<d['grip']<prev['grip'] or np.dot(prev['open_damping'],wrist)>=0.):return
        n=np.linalg.norm
        u,v=n(wrist),n(tcp)
        r=n(np.subtract(d['tip'],a['tip'])[:2])
        if not (d['phase']=='open' and d['tick']-a['tick']==elapsed and a['xy']<=.025
                and .003<r<.045 and .001<d['lag']<.042 and d['error']<.076
                and u>.010 and v>.016 and wrist@tcp>.7*u*v and remaining>1e-5):return
        move=-wrist/u*min(.0025,u-.010,v-.016,remaining)
        if n(wrist+move)<u and n(tcp+move)<v and n(move)>1.e-5:return move


class Withdrawal:
    """Adapt a withdrawal only after a confirmed opening request.

    At height, track the world location where the hand opened, even if the
    platform has moved since. At low height, one temporary reduction of the
    requested lift offset can release an opening finger under residual load.
    """
    def __init__(self):
        self.samples=deque(maxlen=21)
        self.release_at=None
        self.rebase=False
        self.used=0.
        self.early=False
    def update(self,dt,offset,g,lag,err,opened,prior,request,clear,pause,*,reload=None):
        d=float(np.linalg.norm(offset[:2]))
        up=-float(offset[2])
        self.samples.append((dt,up,d,g,lag,err))
        if not self.rebase and clear>=12 and raised_drift(self.samples,dt):
            self.rebase=True
        if self.rebase:
            # Once beyond the old clamp, never snap back to its old centre.
            request[:2]=prior[:2]
            if pause or up<.080 or clear<6 or abs(g)>.002 or err>=.052 or d>.09 or abs(lag)>.035:
                return 'clearance_wait'
            move=rebase_step(prior,opened,offset,.050-self.used)
            self.used+=float(np.linalg.norm(move-prior[:2]))
            request[:2]=move
            return 'world_clearance'
        if (self.release_at is None and reload is not None and pause
                and early_reload(self.samples,dt,*reload)):
            self.release_at=dt
            self.early=True
        if self.release_at is None and open_stalled(self.samples,dt):self.release_at=dt
        if self.release_at is None or dt-self.release_at>=40:return None
        if (abs(g)>.09 or abs(g)<.002 or not -.045<up<.066 or d>=.043 or err>=.05
            or not -.025<lag<-.002):
            self.release_at=dt-40
            return None
        # Remove up to 2 mm of excess spring displacement at a time.
        # No request below the measured tip. Do not close the gripper.
        if self.early:
            # Never push down on a caught finger. Leave at least 4 mm
            # above the measured wrist and 6 mm above the measured tip.
            if (reload is None or not np.isfinite(reload).all() or not pause
                    or reload[2]<=.004 or lag>=-.006 or abs(g)>=.03):
                self.release_at=dt-40
                return None
            request[:2]=prior[:2]
            request[2]=prior[2]+max(.006+lag,.004-reload[2],-.002)
            return 'unload_reload'
        request[:2]=prior[:2]
        request[2]=prior[2]+float(np.clip(.006+lag,-.002,.0))
        return 'unload_open'


# Requested downstroke versus observed height relative to the old part's
# grasp. The demonstration summary and risk model are reproducible using
# feedback_descent_fit. No held-out or simulated state enters this action.
DESCENT_HEIGHT=np.array([0.05,0.06,0.07,0.08,0.09,0.098,0.11,0.123])
DESCENT_STEP=np.array([0.00513118505,0.00563824223,0.0056515336,0.00703758048,0.00822144747,0.00803422928,0.00881052017,0.00954169035])
DESCENT_MEAN=np.array([1.60108991243,-0.0005056356,0.00474015547,0.02211234559,0.00031519488,0.01539470549,0.00192895316,-0.00226380838])
DESCENT_SCALE=np.array([0.00310854411,0.00287919257,0.00140266644,0.00124399768,0.00102043304,0.00067893186,0.00075768329,0.00086942312])
DESCENT_COEF=np.array([-0.42182620809,-0.19973946975,-0.46748806062,-0.21526716488,0.03591176893,-0.14640389112,-0.24001035245,0.37333941,-0.79401531454])


def descent_features(history,h,residual):
    """Four public measurements ending before the final descent."""
    if len(history)<4 or not .098<=h<.123 or len(residual)!=2:return
    a=history[-4:]
    t=a[-1]['tick']
    if not all(v['phase']=='lower' and v['tick']==t+4*(i-3)
               and v.get('wrist_lead_xy') is not None for i,v in enumerate(a)):return
    b=np.asarray([[v['grip'],v['lag'],v['error'],v['xy'],v['tip'][2],
                   *v['wrist_lead_xy']] for v in a],float)
    if (b.shape!=(4,7) or not np.isfinite(b).all() or not np.isfinite(residual).all()
            or not 1.30<b[:,0].min()<=b[:,0].max()<1.665
            or b[:,2].max()>=.100 or b[-1,3]>=.045 or np.linalg.norm(residual)>=.044
            or not .003<b[-1,1]<.075 or not .003<b[-2,4]-b[-1,4]<.029):return
    return np.r_[b[-1,0],residual,b[-1,1],b[-1,0]-b[0,0],b[-2,4]-b[-1,4],b[-1,5:]-b[0,5:]]


def descent_risk(x):
    a=np.clip((x-DESCENT_MEAN)/DESCENT_SCALE,-4.,4.)
    return float(1./(1.+np.exp(-np.r_[a,1.]@DESCENT_COEF)))


class ExpertDescent:
    """Slow a risky approach toward the demonstrated median before contact."""
    def __init__(self):
        self.checked=False
        self.begin=None
        self.previous=None

    def step(self,history,h,residual,amount,step):
        if not history or not np.isfinite([h,amount,step]).all() or step<=0:return amount
        row=history[-1]
        t=row['tick']
        if not self.checked and h<DESCENT_HEIGHT[-1]:
            self.checked=True
            x=descent_features(history,h,residual)
            if x is None:return amount
            risk=descent_risk(x)
            row['descent_risk']=risk
            if risk<.50:return amount
            self.begin=t
            self.previous=t-4
        if self.begin is None:return amount
        if (t!=self.previous+4 or not 0<=t-self.begin<48 or row['phase']!='lower'
                or not DESCENT_HEIGHT[0]<=h<DESCENT_HEIGHT[-1] or amount>=0.
                or not 1.30<row['grip']<1.665 or not .001<row['lag']<.078
                or not 0.<=row['xy']<.043 or not 0.<=row['error']<.10
                or not np.linalg.norm(residual)<.044):
            self.begin=None
            return amount
        self.previous=t
        # Only reduce the next vertical command, only on the original
        # approach. Release support, probe and motion checks are unchanged.
        cap=min(step,float(np.interp(h,DESCENT_HEIGHT,DESCENT_STEP)))
        return max(amount,-cap)


# Fit with feedback_landing_fit on earlier placement telemetry. The inputs
# describe the approach, with no release or assessment information.
APPROACH_MEAN=np.array([.025793111,1.599170519,-.001718027,-.014052091,-.002224361,.00045429])
APPROACH_SCALE=np.array([.007740218,.011358836,.009770391,.002852666,.004799909,.005904832])
APPROACH_FIT=np.array([-.164807976,.283079174,-.26147091,-.221651366,.302968967,.170493937,1.188452455])


def early_cross(history,above,actual):
    if len(history)<4:return None
    a=history[-4:]
    t=a[-1]['tick']
    if (not all(q['phase']=='lower' and q['tick']==t+4*(i-3) for i,q in enumerate(a))
            or not .075<=above<.098 or len(actual)!=2):return None
    r=np.asarray([[q['tip'][2],q['lag'],q['grip'],q['error'],q['xy']]for q in a],float)
    if not (np.isfinite(r).all() and np.isfinite(actual).all()
            and 1.30<min(r[:,2])<=max(r[:,2])<1.665
            and .002<r[-1,1]<.080 and np.max(r[:,3])<.10 and
            np.linalg.norm(actual)<.044 and r[-1,4]<.045):return None
    x=r[-1]
    return np.r_[x[1],x[2],x[2]-r[0,2],x[0]-r[-2,0],actual]


def landing_risk(x):
    scaled=np.clip((x-APPROACH_MEAN)/APPROACH_SCALE,-4.,4.)
    return float(1./(1.+np.exp(np.r_[scaled,1.]@APPROACH_FIT)))


class Landing:
    """Reduce only the downward request as the gripper meets resistance."""
    def __init__(self):
        self.checked=False
        self.start=None
        self.previous=None
        self.risk=None

    def step(self,history,above,residual,amount,step):
        if not history or not np.isfinite([above,amount,step]).all() or step<=0:return amount
        row=history[-1]
        t=row['tick']
        if not self.checked and above<.098:
            self.checked=True
            x=early_cross(history,above,residual)
            if x is None:return amount
            self.risk=landing_risk(x)
            row['landing_risk']=self.risk
            if self.risk<.44:return amount
            self.start=t
            self.previous=t-4
        if self.start is None:return amount
        if (not 0<=t-self.start<16 or t-self.previous!=4 or row['phase']!='lower'
                or not .060<above<.098 or amount>=0. or not .010<row['lag']<.078
                or not 1.30<row['grip']<1.665 or not row['error']<.10
                or not row['xy']<.043 or not np.linalg.norm(residual)<.044):
            self.start=None
            return amount
        # Bound the duration, leave the hand closed and request no additional
        # downward travel while position error exceeds two normal steps.
        allowed=min(.5*step,max(0.,2.*step-row['lag']))
        self.previous=t
        return max(amount,-allowed)


# Each demonstration contributes one vote. The first two limits are the
# 75th percentiles of peak lateral and axial tip error near the mount.
# The third is the corresponding ordinary (within-episode p90) axial lag.
# See feedback_envelope_fit.py for the exact training filter and transform.
TRACKING_ENVELOPE=(.044469643384,.038954377174,.035432577133)


class PlacementEnvelope:
    """Shorten simultaneous lateral and downward requests on a stalled edge.

    Never advance, rotate or open the hand. Ordinary support observations and
    post-release camera checks remain the only routes to the next stage.
    """
    def __init__(self):
        self.arm=None
        self.started=None
        self.last=None
        self.closed=False
        self.horizontal=0.
        self.vertical=0.

    def step(self,history,above,fall,delta,residual,tip_lead,wrist,profile):
        if self.closed or len(history)<2:return
        active=self.started is not None
        old,self.arm=self.arm,None
        if active:self.closed=True
        row=history[-1]
        t=row['tick']
        prev=history[-2]
        lag=row['lag']
        step=profile['lower_step']
        nominal=TRACKING_ENVELOPE[2]
        if (row['phase']!='lower' or prev['phase']!='lower' or prev['tick']!=t-4
                or not np.isfinite(np.r_[row['tip'],prev['tip'],row['grip'],t,lag,row['xy'],
                    row['error'],above,fall,delta,residual,tip_lead,wrist,step]).all()
                or not (fall>=profile['min_fall'] and .012<above<.060
                    and .025<row['xy']<.043 and np.linalg.norm(residual)<.045
                    and 1.30<row['grip']<1.665 and lag<.091 and row['error']<.100
                    and np.linalg.norm(np.subtract(row['tip'],prev['tip']))<profile['max_step']
                    and 0.<2*step<nominal)):
            return
        distance=float(np.linalg.norm(tip_lead))
        unit=tip_lead/max(1.e-8,distance)
        if (distance>=.145 or distance<.025 or lag<2*step
                or float(delta@unit)<.75*row['xy'] or float(wrist[:2]@unit)<.012):
            return
        if not active:
            if lag<=TRACKING_ENVELOPE[1] or distance<=TRACKING_ENVELOPE[0]:return
            if old!=t-4:
                self.arm=t
                return
        elif t!=self.last+4 or t-self.started>=48:
            return
        # Move towards the observed wrist, away from the load. The lateral
        # adjustment must reduce both the tip and wrist tracking errors.
        xy=max(0.,min(.16*step,distance-TRACKING_ENVELOPE[0],
                      float(wrist[:2]@unit)-.012,.016-self.horizontal))
        dz=max(0.,min(.25*step,lag-nominal,.026-self.vertical))
        if xy+dz<1.e-6 or (dz>0. and wrist[2]+dz>0.):return
        move=np.r_[-xy*unit,dz]
        if np.linalg.norm(wrist+move)>=np.linalg.norm(wrist):return
        if not active:self.started=t
        self.last=t
        self.closed=False
        self.horizontal+=xy
        self.vertical+=dz
        return move


class MountCompliance:
    """Relieve a loaded wrist that is rotating over the edge of the mount.

    The desired XY and orientation stay fixed during relief. The correction
    reduces only an existing vertical tracking error. It never opens the hand.
    Any subsequent grasp release still needs the original support checks.
    """
    def __init__(self):
        self.start=None
        self.last=None
        self.done=False
        self.used=0.
        self.initial=None

    def step(self,history,above,angle,wrist,lead,delta,residual,fall,profile):
        if self.done or len(history)<4:return None
        active=self.start is not None
        r=history[-4:]
        q=r[-1]
        t=q['tick']
        if active:self.done=True
        if not (all(x['phase']=='lower' and x['tick']==t+4*(i-3) for i,x in enumerate(r))
                and np.isfinite(np.r_[above,angle,wrist,lead,delta,residual,fall]).all()
                and fall>=profile['min_fall'] and .012<above<.065
                and .025<q['xy']<.043 and 1.2<q['grip']<1.665
                and .040<q['lag']<.091 and q['error']<.10
                and np.linalg.norm(residual)<.045 and .10<angle<.40):
            return None
        direction=delta/max(1.e-8,np.linalg.norm(delta))
        if not active:
            if not (all(.025<x['xy']<.043 and .040<x['lag']<.091 and 1.2<x['grip']<1.665 for x in r)
                    and np.ptp([x['tip'][2]for x in r])<.004
                    and angle>=.17 and .060<=np.linalg.norm(lead)<=.14
                    and lead@direction>=.05 and wrist@direction>=.020):return None
            self.start=t
            self.initial=np.asarray(q['tip'])
        elif (t!=self.last+4 or t-self.start>=56
                or np.linalg.norm(self.initial-q['tip'])>.015
                or lead@direction<.015 or wrist@direction<0.):return None
        self.last=t
        # Use the demonstrated step scale. Leave enough lag for the existing
        # support detector, even if the measured tip remains stationary.
        dz=min(.25*profile['lower_step'],q['lag']-max(.037,2.15*profile['lower_step']),.045-self.used)
        if dz<=1.e-6:
            self.done=True
            return None
        self.done=False
        self.used+=dz
        return float(dz)


class ReleaseCheck:
    """Bound the stored downstroke before opening. Watch for a second finger load."""
    def __init__(self):
        self.mode=None
        self.started=None
        self.open_seen=False
        self.pause_until=None
        self.used=0.
        self.unwind_last=None
        self.unwind_total=0.
    def unwind(self,t,contact,dz,lag,wrist,tip):
        """Damp a large sideways request while releasing a supported downstroke.

        Input vectors are previous request minus measured position in the
        robot frame. No new target or inferred contact is introduced. Only
        shorten both leads, never continuing after a gap or change of sign.
        """
        if self.mode not in ('unwind_only','unwind','intent') or self.started is None:return
        age=t-self.started
        if age not in (0,4,8) or (age and self.unwind_last!=t-4):return
        if not np.isfinite(np.r_[wrist,tip,dz,lag]).all() or dz<=0. or lag<=.040:return
        norm=float(np.linalg.norm(wrist))
        distance=float(np.linalg.norm(tip))
        if not age and (not contact or lag<=.060 or distance<=.060):return
        if norm<=.012:return
        u=wrist/norm
        size=min(.005,.015-self.unwind_total,norm-.012,float(tip@u))
        if size<1.e-5:return
        correction=-size*u
        if np.linalg.norm(wrist+correction)>=norm or np.linalg.norm(tip+correction)>=distance:return
        return correction
    def relieve(self,t,contact,lag,step):
        if self.mode not in ('pressure','both','early','clear','probe','probe_clear','unwind_only','unwind','intent'):return None
        if self.started is None:
            if not contact or lag<=.040:return None
            self.started=t
        if t-self.started>112:raise ValueError('persistent downward lag at release')
        if lag>.040:
            # Hold the commanded orientation, wheels and XY. Bring the
            # position request closer to the observed, supported fingertip.
            return float(min(.5*step,lag-.034))
        if contact:return None
        if lag<2*step:
            # Approach the support threshold slowly after pressure recedes.
            return -float(min(.20*step,2.15*step-lag))
        return 0.
    def recover_xy(self,d,lag,step):
        # A downward spring release can push a supported part just outside
        # the 25 mm seat radius. Reacquire only while nearly unloaded.
        radius=float(np.linalg.norm(d[:2]))
        if (self.started is None or not .025<radius<=.035 or
              not 1.5*step<=lag<=.040 or self.used>=.012):return np.zeros(2)
        move=_cap(np.asarray(d[:2]),min(.002,radius-.023,.012-self.used))
        self.used+=float(np.linalg.norm(move))
        return move
    def pause(self,elapsed,g):
        if self.mode not in ('rebound','both','early','clear','probe','probe_clear','unwind_only','unwind','intent') or not 0<=elapsed<=112:return False
        mag=abs(float(g))
        if mag<.001:self.open_seen=True
        if self.open_seen and mag>.002:
            self.pause_until=elapsed+16
        return self.pause_until is not None and elapsed<=self.pause_until

class Install:
    def __init__(self,found,cmd,history,tilt=.5,verifier=None,mode=None):
        assert tilt in (0.,.5)
        assert cmd and cmd[-1][-1,15]<0 and found['held']>=6
        assert sum(x['visual_class']=='replacement' for x in found['visual'])>=2
        assert found['release']<found['close']<len(cmd)*4
        self.cmd,self.history=cmd,history
        self.p=json.loads(Path('out/recheck/intent-install/profile.json').read_text())
        assert self.p['ntrain']==685
        self.start=np.array(found['start'])
        self.old=np.array(found['old'])
        self.peak=float(found['peak'])
        self.axis=np.array(found['orientation'])
        self.above=Rotation.from_rotvec(tilt*np.asarray(self.p['tilt'])).as_matrix()@self.axis
        self.spin=self.p['spin']*(.5 if tilt else 1.)
        with np.load('out/finish/rim-drive.npz') as z:self.drive=z['gain']
        with np.load('out/recheck/models/anchor-onpolicy-0.npz') as z:self.cap=z['cap']
        self.stage='raise'
        self.cut=4*len(cmd)
        self.log=[];self.events=[]
        self.before=deque(maxlen=7)
        self.prev=self.release=self.exit_tick=self.unloaded=self.failed=self.reason=None
        self.support=self.clear=self.retracted=0
        self.seated=self.done=False
        self.verifier=verifier
        self.route=None
        self.placement=None
        self.relief=None
        self.relax=[]
        self.release_check=ReleaseCheck()
        self.mount_compliance=MountCompliance()
        self.withdrawal=Withdrawal()
        self.contact_probe=ContactProbe()
        if mode in ('unload','coupled','momentum','flexible','reactive'):
            fit=json.loads(Path('out/recheck/field/hinge-v1.json').read_text())
            assert fit['split']=='train' and fit['release']['n']==683
            self.relief=fit['release']
            self.mount_height=float(fit['mount_height'])
            mode='consensus'
        self.corroborate=mode in ('consensus','flat')
        if self.corroborate:mode='balance' if mode=='consensus' else 'level'
        if mode:
            from feedback_insertion import Placement
            self.placement=Placement(found.get('grasp_view'),verifier,self.old,mode)
            self.axis=self.placement.orient(self.axis)

    def _stage(self,phase):
        if self.stage!=phase:
            self.stage=phase
            self.events.append(dict(tick=self.t,phase=phase))

    def _stop(self,why):
        if self.failed is None:
            self.failed,self.reason=self.t,why
            self._stage('stopped')
            self.events[-1]['reason']=why
        row=self.cmd[-1][-1].copy()
        row[16:]=0.
        return row

    def _observe_release(self):
        # Store only public poses for estimating a later approach from the
        # geometry at the verified release. No images or actions are replayed.
        from night_close_policy import Approach
        self.route=Approach((),None,self.release,'press')
        for t,obs in self.before:self.route.capture(obs,t)

    def _action(self,obs):
        tips,local,root,basis=_measured(obs)
        tip=tips[1]
        g=float(obs['gripper_pos'][1])
        out=self.cmd[-1][-1].copy()
        out[16:]=0.
        q=_rot(out)
        cmdtip=out[7:10]-.21*q[:,0]
        now=basis.T@(tip-root)
        lag=now[2]-cmdtip[2]
        err=float(np.linalg.norm(local-out[7:10]))
        p=self.p
        goal=self.old
        if self.placement is not None and self.release is None:
            goal=self.placement.goal(self.t,tip,obs,self.stage)
        d=basis.T@(goal-tip)
        radius=float(np.linalg.norm(d[:2]))
        self.log.append(dict(tick=self.t,phase=self.stage,tip=tip.tolist(),lag=float(lag),error=err,
                             grip=g,xy=radius))
        damping=getattr(self,'opening_damping',False)
        if damping and (self.release is None or self.t-self.release<=20):
            observed=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
            w=(basis@out[7:10]+root-obs['eef_pos'][1])[:2]
            lead=(basis@cmdtip+root-tip)[:2]
            self.log[-1].update(open_lead=[w.tolist(),lead.tolist()],
                open_angle=float(Rotation.from_matrix(basis@q@observed.T).magnitude()))
        if getattr(self,'expert_descent',False) and self.release is None:
            self.log[-1]['wrist_lead_xy']=(basis@(out[7:10]-local))[:2].tolist()
        if self.t-self.cut>1680:return self._stop('installation timeout')
        if abs(lag)>.10 or err>.125 or np.linalg.norm(tips[0]-tip)<.23:
            return self._stop('installation clearance or tracking')
        if self.release is not None:
            out[15]=1.
            self.route.capture(obs,self.t)
            pause=self.release_check.pause(self.t-self.release,g)
            self.clear=self.clear+1 if abs(g)<.45 else 0
            if self.clear>=6:
                self._stage('withdraw')
                if self.unloaded is None:self.unloaded=self.t
                offset=basis.T@(self.released_tip-tip)
                speed=.5*p['lower_step']
                if offset[2]>-.15:
                    out[9]+=min(speed,max(0.,.18*(.15+offset[2])),max(0.,lag+2*speed))
                if not pause:
                    out[7:9]=np.clip(out[7:9]+np.clip(.15*offset[:2],-.5*speed,.5*speed),
                                        self.released_xy-.025,self.released_xy+.025)
                else:self.log[-1]['finger_reload']=True
                if self.release_check.mode in ('clear','probe_clear','unwind','intent'):
                    prior=self.cmd[-1][-1,7:10]
                    reload=None
                    if getattr(self,'post_release',False) and 52<=self.t-self.release<=96:
                        observed=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
                        tilt=float(Rotation.from_matrix(basis@q@observed.T).as_rotvec()[1])
                        reload=(self.release_check.open_seen,tilt,float(prior[2]-local[2]))
                    change=self.withdrawal.update(self.t-self.release,offset,g,lag,err,
                            self.released_xy,prior,out[7:10],self.route.clear,pause,reload=reload)
                    if change is not None:
                        self.log[-1].update(clearance_change=change,
                             clearance_total=float(self.withdrawal.used))
                        if (np.linalg.norm(out[7:10]-local)>.095 or
                                np.max(np.abs(out[7:9]-prior[:2]))>.002501):
                            return self._stop('withdrawal correction limit')
                if -offset[2]>=.08 and np.linalg.norm(offset[:2])<.045:
                    if self.exit_tick is None:self.exit_tick=self.t
                    self.retracted+=1
                    if self.verifier is not None:
                        self.seated=bool(self.verifier.observe(obs))
                    if self.retracted>=13 and self.route.clear>=13 and self.seated:
                        self._stage('seated')
                        self.done=True
                    elif self.retracted>=110:return self._stop('replacement seating unconfirmed')
                else:self.retracted=0
            else:
                self.retracted=0
                if (damping and self.release_check.mode in ('clear','unwind')
                        and not pause and not self.release_check.open_seen
                        and self.cmd[-1][-1,15]>.99 and self.t-self.release<=20):
                    move=ReleaseLoad.reduce(self.log,self.t-self.release,
                        out[7:9]-local[:2],cmdtip[:2]-now[:2],
                        .0075-np.linalg.norm(out[7:9]-self.released_xy))
                    if move is not None:
                        xy=out[7:9]+move
                        if (np.linalg.norm(xy-self.released_xy)<=.007501 and
                                np.linalg.norm(xy-local[:2])<np.linalg.norm(out[7:9]-local[:2])):
                            out[7:9]=xy
                            self.log[-1]['open_damping']=move.tolist()
                if self.relief and g>.45 and self.t-self.release>=self.relief['ticks']:
                    # Do not let pressure from the previous downstroke trap an
                    # opening finger. Relieve only a stalled, partially open jaw.
                    if (g<1.43 and np.linalg.norm(tip[:2]-self.released_tip[:2])<.048
                        and self.t-self.release<=148 and err<.076 and lag>-.035):
                        raised=float(tip[2]-self.released_tip[2])
                        if raised<self.relief['withdraw']:
                            dz=max(0.,min(.5*p['lower_step'],lag+self.relief['lag'],
                                self.relief['withdraw']-raised+lag))
                            out[9]+=dz
                            self.relax.append(dict(tick=self.t,dz=dz,raised=raised,jaw=g,lag=float(lag)))
                if self.t-self.release>160:return self._stop('jaw did not open after seating')
            return out
        if not (1.<g<1.665 and out[15]<0):return self._stop('lost replacement load')
        if self.stage=='lower' and radius>.10:return self._stop('lateral drift near fixture')
        self.before.append((self.t,{k:obs[k].copy() for k in ('joint_pos','gripper_pos','eef_pos','eef_quat')}))
        self.peak=max(self.peak,float(tip[2]))
        rise=tip[2]-self.start[2]
        if self.stage=='raise' and rise>=p['min_rise']:self._stage('carry')
        if self.stage=='carry' and rise>=p['min_rise'] and radius<=.05:self._stage('lower')
        lower=self.stage=='lower'
        contact=lower and supported(p,tip,self.prev,d,self.peak,lag,g)
        if (lower and not contact and getattr(self,'placement_envelope',False)
                and self.placement is not None and self.placement.adjusted
                and self.placement.samples and self.placement.samples[-1]['tick']==self.t
                and self.release_check.started is None and self.contact_probe.start is None):
            fresh=self.placement.samples[-1]
            residual=np.subtract(fresh['target'],fresh['estimated'])[:2]
            if not hasattr(self,'envelope'):self.envelope=PlacementEnvelope()
            move=self.envelope.step(self.log,-d[2],self.peak-tip[2],d[:2],residual,
                                    cmdtip[:2]-now[:2],out[7:10]-local,p)
            if move is not None:
                from feedback_insertion import tracking
                previous=out[7:10].copy()
                out[7:10]+=move
                if (not tracking(out,local,q,now,previous)
                        or np.linalg.norm(out[7:10]-local)>=np.linalg.norm(previous-local)
                        or np.linalg.norm(out[7:10]-previous)>.005
                        or out[9]<previous[2]):
                    return self._stop('placement relief tracking limit')
                self.log[-1].update(load_relief=(out[7:10]-previous).tolist(),
                                    lateral_load=float(np.linalg.norm(cmdtip[:2]-now[:2])))
                self.support=0
                self.prev=tip.copy()
                return out
        if (lower and not contact and getattr(self,'soft_mount',False)
                and self.placement is not None and self.placement.adjusted
                and self.placement.samples and self.placement.samples[-1]['tick']==self.t
                and self.release_check.started is None and self.contact_probe.start is None):
            fresh=self.placement.samples[-1]
            residual=np.subtract(fresh['target'],fresh['estimated'])[:2]
            observed=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
            angle=float(Rotation.from_matrix(basis@q@observed.T).magnitude())
            move=self.mount_compliance.step(self.log,-d[2],angle,out[7:9]-local[:2],
                                         cmdtip[:2]-now[:2],d[:2],residual,self.peak-tip[2],p)
            if move is not None:
                from feedback_insertion import tracking
                prior=out[7:10].copy()
                out[9]+=move
                if (not tracking(out,local,q,now,prior)
                        or out[9]<=prior[2] or np.linalg.norm(out[7:10]-local)>.11):
                    return self._stop('mount relief tracking limit')
                self.log[-1].update(mount_relief=float(out[9]-prior[2]),mount_angle=angle)
                self.support=0
                self.prev=tip.copy()
                return out
        if lower:
            dz=self.release_check.relieve(self.t,contact,lag,p['lower_step'])
            if dz is not None:
                self.support=0
                self.prev=tip.copy()
                if radius>.035:return self._stop('fixture moved during pressure relief')
                if abs(lag-dz)>.10:return self._stop('release tracking limit')
                old=out[7:10].copy()
                out[9]+=dz
                motion=self.release_check.unwind(self.t,contact,dz,lag,old[:2]-local[:2],
                                                 cmdtip[:2]-now[:2])
                if motion is not None:out[7:9]+=motion
                adjust=self.release_check.recover_xy(d,lag,p['lower_step'])
                if np.any(adjust):
                    out[7:9]+=adjust
                    self.log[-1]['recenter']=adjust.tolist()
                if self.placement is not None:
                    from feedback_insertion import tracking
                    if not tracking(out,local,q,now,old):
                        return self._stop('unsupported release correction')
                if np.linalg.norm(local-out[7:10])>.125:return self._stop('release command limit')
                if motion is not None:
                    delta=out[7:9]-old[:2]
                    length=float(np.linalg.norm(delta))
                    if length>1.e-6 and out[9]>old[2]:
                        self.release_check.unwind_total+=length
                        self.release_check.unwind_last=self.t
                        self.log[-1].update(unwind_m=length,wrist_lead=float(np.linalg.norm(old[:2]-local[:2])),
                                        tip_lead=float(np.linalg.norm(cmdtip[:2]-now[:2])),
                                        unwind_total=self.release_check.unwind_total)
                self.log[-1]['relieve']=dz
                return out
        learned=False
        if (lower and not contact and self.release_check.mode=='intent'
                and self.placement is not None and self.placement.adjusted
                and self.relief and self.contact_probe.start is None
                and self.release_check.started is None and self.peak-tip[2]>=p['min_fall']):
            from feedback_release_intent import confirm
            learned=confirm(self.log,self.placement.samples,self.placement.mount,self.mount_height)
            if learned:self.log[-1]['intent_release']=True
        if contact or learned:
            self.support=self.support+1 if contact else 0
            self.prev=tip.copy()
            if self.support>=2 or learned:
                self.release=self.t
                self.released_tip=tip.copy()
                if self.corroborate and self.verifier is not None and self.placement is not None:
                    recent=self.placement.samples[-3:]
                    if len(recent)==3 and all(item['phase']=='lower' and item['tick']==self.t-8+4*j
                                              for j,item in enumerate(recent)):
                        predictions=np.array([item['estimated'] for item in recent])
                        stable=np.linalg.norm(predictions-predictions[-1],axis=1).max()
                        if stable<.015:self.verifier.release_estimate=np.median(predictions,0)
                self.released_xy=out[7:9].copy()
                out[15]=1.
                self._stage('open')
                self._observe_release()
            return out
        self.support=0
        self.prev=tip.copy()
        if (lower and self.release_check.mode in ('probe','probe_clear','unwind','intent') and self.placement is not None
                and self.release_check.started is None):
            amount=self.contact_probe.step(self.log,self.placement.samples,p,
                                           -d[2],self.peak-tip[2],tip)
            if amount is not None:
                from feedback_insertion import tracking
                # Keep base, orientation, XY and grip at the last safe request.
                old=out[7:10].copy()
                out[9]-=amount
                if not tracking(out,local,q,now,old):
                    return self._stop('fixture probe tracking limit')
                self.log[-1]['fixture_probe']=float(old[2]-out[9])
                self.log[-1]['fixture_probe_requested']=amount
                return out
        out[10:14]=turn(out[10:14],self.axis if lower else self.above,self.spin)
        if self.stage=='carry' and rise>=p['min_rise']:
            u,v=np.clip(self.drive*d[:2],-self.cap,self.cap)
            out[16:]=[u-v,u+v,u+v,u-v]
        before_tip=cmdtip.copy()
        if lower:cmdtip[:2]+=_cap(.22*d[:2],p['lower_step'])
        target=self.old[2]+p['above'] if lower else self.start[2]+p['rise']
        rise_step=np.clip(.22*(target-tip[2]),-p['lower_step'],p['lift_step'])
        if self.placement is not None:
            # Avoid building up an upward request when FK lags the gripper.
            if rise_step>0:rise_step=min(rise_step,max(0.,lag+.072))
            elif lower:rise_step=max(rise_step,min(0.,lag-.078))
        if (lower and (getattr(self,'landing',False) or getattr(self,'expert_descent',False))
                and not contact and self.placement is not None
                and self.placement.adjusted and self.release_check.started is None
                and self.contact_probe.start is None and self.placement.samples
                and self.placement.samples[-1]['tick']==self.t):
            fresh=self.placement.samples[-1]
            residual=np.subtract(fresh['target'],fresh['estimated'])[:2]
            before_step=rise_step
            earlier=getattr(self,'expert_descent',False)
            if not hasattr(self,'landing_check'):
                self.landing_check=ExpertDescent() if earlier else Landing()
            rise_step=self.landing_check.step(self.log,-d[2],residual,rise_step,p['lower_step'])
            if rise_step>before_step:
                field='descent_saved_m' if earlier else 'landing_saved_m'
                self.log[-1][field]=float(rise_step-before_step)
        cmdtip[2]+=rise_step
        if (lower and self.release_check.mode=='early' and self.placement is not None
                and self.peak-tip[2]>=p['min_fall'] and self.release_check.started is None):
            if edge_support(self.log,-d[2]):
                self.release_check.edge=True
            if (getattr(self.release_check,'edge',False) and radius<=.035 and
                    .014<-d[2]<.075 and lag>.028 and 1.2<g<1.665 and rise_step<=0.):
                cmdtip=unwind_tip(before_tip,cmdtip,now)
                self.log[-1].update(anti_windup=True,
                    limited_xy=float(np.linalg.norm(cmdtip[:2]-now[:2])),
                    limited_z=float(now[2]-cmdtip[2]))
        before=out[7:10].copy()
        out[7:10]+=_cap(cmdtip+.21*_rot(out)[:,0]-out[7:10],.045)
        if self.placement is not None:
            from feedback_insertion import tracking
            if not tracking(out,local,_rot(out),now,before):
                out[7:14]=self.cmd[-1][-1,7:14]
                out[16:]=0.
        if abs(now[2]-out[9]+.21*_rot(out)[2,0])>.115 or np.linalg.norm(local-out[7:10])>.125:
            return self._stop('installation request exceeds tracking tolerance')
        return out

    def predict(self,obs):
        self.t=4*len(self.cmd)
        if self.done or self.failed is not None:raise RuntimeError('installation has finished')
        try:row=self._action(obs)
        except ValueError as e:row=self._stop(str(e))
        assert row.shape==(20,) and np.isfinite(row).all()
        assert bool(row[15]>0)==(self.release is not None)
        assert row[14]>0 and np.max(np.abs(row[16:]))<=1.
        chunk=np.repeat(row[None],4,0).astype(np.float32,copy=False)
        self.cmd.append(chunk.copy())
        self.history.append((float(obs['gripper_pos'][1]),float(obs['eef_pos'][1,2])))
        return chunk

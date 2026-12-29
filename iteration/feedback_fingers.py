"""Estimate unsecured +Y contact from the two distal linkages and the measured tip.

No labels, scores, object positions, saved trajectories or simulator state. Only
the ordinary approach or an unloaded, lower second pass can be requested.
"""
import numpy as np
from collections import deque

FINGERS=[69,70,72,75,76]

def response(trace):
    """Return elapsed ticks, normal travel, span over the five linkage readings,
    motor excursion, change in relative closure, and normal tracking range.
    """
    a=np.asarray(trace,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=9 or not 5<=len(a)<=20 or not np.isfinite(a).all()
        or not (np.diff(a[:,0])==4).all() or not np.all(a[:,-1]==1)):return
    depth=a[:,1]
    if not (.220<depth.min() and depth.max()<.307):return
    q=a[:,2:7]
    return dict(span=int(a[-1,0]-a[0,0]),travel=float(depth[-1]-depth[0]),
                largest=float(np.max(np.ptp(q,axis=0))),jaw=float(np.ptp(q[:,0])),
                flex=float(np.ptp(q[:,1]+q[:,2])),
                lo=float(a[:,7].min()),hi=float(a[:,7].max()))

def unopposed(history):
    a=response(history[-11:])
    b=response(history[-5:])
    return bool(a and b and a['span']==40 and b['span']==16 and a['largest']<.00028
                and .00025<b['travel']<.004 and .0015<b['lo'] and b['hi']<.0078)

def weak(history):
    a=response(history)
    return bool(a and 44<=a['span']<=68 and .0009<a['lo'] and a['hi']<.0085
                and .001<a['jaw']<.006 and a['flex']+.00002<.50*(a['jaw']+.00002)
                and abs(a['travel'])<.002)

def held(gate):
    items=gate.samples[-6:]
    return bool(len(items)==6 and gate.retained() and all(
        x['fresh'] and x['aligned'] and x['state']=='held' for x in items)
        and (np.diff([r['tick'] for r in items])==4).all()
        and np.ptp([r['angle']for r in items])<.002)

class Retest:
    """A second pass is allowed once, only after the measured normal retreat."""
    def start(self,t,p):
        # The ordinary withdrawal has measured six unloaded samples more
        # than 70 mm back. Re-enter only if the first hold remained ambiguous.
        if self.phase=='retreat' and self.faces and self.faces[-1]['face']=='y_pos':
            f=self.faces[-1]
            limited=(f['reason']=='pressure limit' and f.get('rearm_limit')==t
                     and getattr(self,'retry_after_pressure',False))
            if ((limited or (f['reason']=='dwell' and self.needs_retest(f))) and not f.get('prior_press')
                and f.get('clear')==t and f.get('retreat_distance',0.)>.070
                and self.good>=6 and self.halt is None and not self.missing
                and self.gate.samples[-1]['tick']==self._finger_tick and held(self.gate)
                and abs(self.gate.samples[-1]['angle']-self.side_load)<.008
                and abs(self.height-p[2])<.039 and self.height-self.floor>.120
                and p[2]-self.floor>.10
                and abs((p[:2]-self.center)@self.tangent)<.019
                and .142<(p[:2]-self.origin[:2])@self.normal<.205):
                f['prior_press']={k:f.get(k) for k in ('approach','contact','retreat','depth',
                    'clear','retreat_distance','reason','height','dwell_requested','weak_load','deflection')}
                # Lower in clear space by less than the median demonstrated
                # sponge descent. The unchanged pressure loop makes a new pass.
                self.height-=.008
                self.phase='approach'
                self.stage=t
                self.still=self.good=0
                self.side_load=self.gate.samples[-1]['angle']
                self.hold_ticks=76
                self.accepted_at=None
                self.contact_motion.clear()
                self.contact_history.clear()
                self._finger_trace.clear()
                self._free_until=None
                f.update(approach=t,contact=None,retreat=None,clear=None,reason=None,
                         height=float(self.height),dwell_requested=self.hold_ticks,rejected=0)
                return
            if limited:
                self.stop(t,'pressure limit')
                return
        self._finger_trace=deque(maxlen=24)
        self._free_until=None
        return super().start(t,p)


class FingerCheck(Retest):
    def needs_retest(self,f):
        return f.get('weak_load')

    def prepare(self,obs,prev):
        self.finger_obs=np.asarray(obs['joint_pos'])[FINGERS].copy()
        return super().prepare(obs,prev)

    def advance(self,t,p,local,target,sample):
        self._finger_tick=sample['tick']
        observe=(self.faces and self.faces[-1]['face']=='y_pos'
                 and self.phase in ('approach','contact') and hasattr(self,'finger_obs'))
        safe=(sample['fresh'] and sample['aligned'] and sample['state']=='held'
              and not self.missing and self.halt is None and self.gate.retained())
        if observe:
            f=self.faces[-1]
            depth=float((p[:2]-self.origin[:2])@self.normal)
            lag=float((self.frame@(target-local))[:2]@self.normal)
            self._finger_trace.append(np.r_[t,depth,self.finger_obs,lag,int(safe)])
            if (safe and self.phase=='contact' and f.get('contact') is not None and
                  t-f['contact']==44 and not f.get('prior_press')):
                history=list(self._finger_trace)[-12:]
                if weak(history):f.update(weak_load=response(history))
        row=super().advance(t,p,local,target,sample)
        if (not observe or not safe or self.phase!='contact' or self.halt is not None
            or self.missing or not self.gate.retained() or f.get('contact')is None
            or f.get('prior_press')):return row
        age=t-f['contact']
        recent=list(self._finger_trace)
        if (age==16 and self._free_until is None and unopposed(recent)
             and abs(p[2]-self.height)<=.012 and depth<.295
             and t-self.stage<432 and abs(sample['angle']-self.side_load)<.003):
            self._free_until=t+108
            f.update(unopposed=t,initial_contact=f['contact'])
        if (self._free_until is None or t>=self._free_until or t-self.stage>=508
            or not unopposed(recent) or abs(sample['angle']-self.side_load)>=.003
            or abs(p[2]-self.height)>.012 or depth>=.295):return row
        # Keep the standard approach lead while the measured fingers remain
        # unloaded. Never reset the approach timer or original load reference.
        self.phase='approach'
        self.still=0
        self.accepted_at=None
        self.contact_history.clear()
        f.update(contact=None,rejected=f.get('rejected',0)+1,
                 free_ticks=f.get('free_ticks',0)+4)
        # Same normal and single-command ceilings as the ordinary approach.
        move=self.frame@(row-local)
        normal=float(move[:2]@self.normal)
        if .002<normal<.006 and lag<.0065:
            nxt=row+self.frame.T@np.r_[self.normal*(.006-normal),0.]
            if np.max(np.abs(nxt-target))<=self.rate:return nxt
        return row

def bind(wipe):
    if getattr(wipe,'finger_bound',False):return
    assert wipe.sides is None
    base=wipe.side_factory
    assert base.confirm_plateau
    class Responsive(FingerCheck,base):
        pass
    wipe.side_factory=Responsive
    wipe.finger_bound=True

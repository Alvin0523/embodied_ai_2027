"""Detect a delayed landing or elevated obstruction using public wrist evidence."""
from __future__ import annotations
import numpy as np
from hybrid_wipe import _measured,_fresh


def area_drop(samples):
    """Compare pre-contact projected area to the current held sponge, 20 ticks after seating."""
    if len(samples)<13:return None
    t=samples[-1]['tick']
    areas=[]
    for i in (12,11,0):
        s=samples[-1-i]
        v=s.get('detection')
        if (s['tick']!=t-4*i or not _fresh(s) or v is None or len(v)<3
                or not np.isfinite(v[2]) or v[2]<=0):return None
        areas.append(float(v[2]))
    return .5*(areas[0]+areas[1])-areas[2]


def decide(height,area,load,retained):
    if not retained or not np.isfinite([height,load]).all() or not -.025<height<.115:return 'normal'
    if (area is not None and np.isfinite(area) and -55.<area<80.
            and abs(load)<.030):return 'clear' if height>.040 else 'observe'
    return 'normal'


def loaded_since_seating(samples,fall):
    """Late load after a settled descent. All observations must be contiguous."""
    if len(samples)<18 or not np.isfinite(fall) or not .004<=fall<.025:return False
    a=samples[-18:]
    if not all(_fresh(s)and s['state']=='held' and s['tick']==a[-1]['tick']-4*(17-i)
               for i,s in enumerate(a)):return False
    angles=np.asarray([s['angle']for s in a])
    if not np.isfinite(angles).all():return False
    change=np.median(angles[:3])-angles[7:]
    return bool(np.max(abs(change[:6]))<.003 and any(np.min(change[i:i+3])>=.003 for i in range(6,9))
                and np.max(abs(change))<.030)

def late_impact(samples,fall):
    """Load that starts in the second half of an observed landing.

    Some sponge contacts begin too late for the original three-sample load
    plateau. Detect one bounded impulse with sustained residual deflection.
    A positive result can only extend the unchanged seat command once.
    """
    if len(samples)<18 or not np.isfinite(fall) or not .005<=fall<.025:return False
    a=samples[-18:]
    if not all(_fresh(s)and s['state']=='held' and s['tick']==a[-1]['tick']-4*(17-i)
               for i,s in enumerate(a)):return False
    angles=np.array([s['angle']for s in a],dtype=float)
    if not np.isfinite(angles).all():return False
    load=np.median(angles[:3])-angles[7:]
    return bool(np.max(abs(load[:6]))<.002 and np.max(abs(load))<.012 and
                np.max(load[6:])>=.003 and np.count_nonzero(load[6:]>=.001)>=3
                and np.median(load[-3:])>=.001)


class Floor:
    """Permit a single second downward approach inside the measured rim."""
    def __init__(self):
        self.retry=False
        self.requested=False
        self.log=[]
        self.delayed=False
        self.check_impulse=False
        self.observed=None

    def prepare(self,w,obs,sample):
        p=w.pressure
        if (p is None or w.failed is not None or w.done or w.sides is not None or
                p.halt is not None or p.touch is None or getattr(w,'turning',False)):return
        if (self.delayed and p.phase=='seat' and p.age-p.touch>40 and
                getattr(p,'hold_limit',40)>40 and
                (not _fresh(sample) or sample['state']!='held' or not w.gate.retained())):
            p.press_min=11
            p.hold_limit=40
        if self.delayed and p.phase=='seat' and p.age-p.touch==40 and self.observed==p.touch:
            # A late change in grip after the camera requested more observation
            # can warrant another 16 ticks at the unchanged seat command.
            if not w.gate.retained():return
            action=None
            if loaded_since_seating(w.gate.samples,self.fall):
                action='late_load'
            elif (self.check_impulse and sample['tick']==w.diag
                  and w.gate.samples[-1]['tick']==w.diag
                  and late_impact(w.gate.samples,self.fall)):
                action='late_impact'
            if action is not None:
                p.press_min=15
                p.hold_limit=56
                self.log.append(dict(tick=w.diag,action=action,extra=16,
                                     fall=self.fall))
            return
        if not ((p.phase=='seat' and p.age-p.touch==20) or (p.phase=='settle' and self.requested)):return
        tips,local,root,frame=_measured(obs)
        point=tips[1]
        h=float(point[2]-p.floor)
        load=float(sample['angle']-p.load)
        ok=bool(_fresh(sample) and sample['state']=='held' and w.gate.retained())
        if p.phase=='seat':
            a=area_drop(w.gate.samples)
            action=decide(h,a,load,ok)
            if action=='observe':
                # Prevent the six-sample shortcut. Lower.advance still
                # enforces the original 40-tick limit without adding force.
                p.press_min=11
                if self.delayed:
                    self.observed=p.touch
                    self.fall=float(p.bottom-point[2])
            if action=='clear':
                if self.retry:action='retry_exhausted'
                else:self.requested=True
            self.log.append(dict(tick=w.diag,action=action,height=h,area=a,load=load))
            return
        # Never shift the contact point until the sponge has actually risen.
        if (self.retry or not ok or p.clear is None or p.age-p.clear<8 or
            not .080<point[2]-p.bottom<.145 or not .12<h<.23 or abs(load)>.022 or
            np.linalg.norm(tips[0]-point)<.28 or np.linalg.norm(point[:2]-p.column)>.043):return
        radial=p.column-p.origin[:2]
        radius=float(np.linalg.norm(radial))
        if not .125<radius<.335:return
        self.requested=False
        self.retry=True
        p.column=p.column-.035*radial/radius
        p.phase='center'
        p.mode='inward'
        p.cut=p.age
        p.initial=p.last=point.copy()
        p.down=p.touch=p.lift=p.clear=p.wall=p.wall_touch=None
        p.press=p.still=p.good=0
        p.press_min=6
        p.hold_limit=40
        self.observed=None
        p.load=sample['angle']
        self.log.append(dict(tick=w.diag,action='retry',height=h,column=p.column.tolist()))
        w._stage('recenter_above_floor')


def install(w):
    w.floor_response=Floor()
    prev=w._command
    def apply(obs,cmd,sample):
        w.floor_response.prepare(w,obs,sample)
        return prev(obs,cmd,sample)
    w._command=apply
    return w

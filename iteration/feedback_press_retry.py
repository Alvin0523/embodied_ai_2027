"""One optional, visually confirmed second approach to the positive X wall.

Observe the first stationary contact at its original pressure and duration.
A laterally sliding pad may be reoriented once, only while fully unloaded.
No scorer, simulator state, original trajectory or seed is available here.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from feedback_slide import lateral_slip,observation
from hybrid_wipe import _measured,_fresh
from feedback_settle import heading,compensate


def can_start(q,released,forward,world_jaw,goal_jaw):
    """Initiate before withdrawing to the shoulder stop on the folded branch."""
    a,b,c,d=q[[54,60,62,64]]
    return bool(.025<=released<.056 and .040<forward<.110 and
                -2.90<a<-2.55 and 2.10<b<2.88 and -.71<c<-.54 and abs(d)<.50 and
                .445<world_jaw<.54 and .425<goal_jaw<.56)


def permitted_step(measured,requested,total):
    """The wrist stays fixed in translation during the free-space roll."""
    return float(np.clip(min(.58-measured,.58-requested,.13-total),0.,.020))


def folded_at_dwell(q,yaw):
    a,b,c,d=q[[54,60,62,64]]
    return bool(-2.90<a<-2.55 and 2.10<b<2.88 and -.74<c<-.70 and
                abs(d)<.50 and .54<yaw<.61)


def further_fold(q,yaw):
    """Observe an adjacent dwell posture without arming a retry yet."""
    a,b,c,d=q[[54,60,62,64]]
    return bool(-2.90<a<-2.55 and 2.10<b<2.88 and -.70<=c<-.54 and
                abs(d)<.50 and .54<yaw<.61)


def persistent_at_40(samples,free_jaw):
    # Separate late observation for the folded high-heading branch only.
    if len(samples)!=11:return False
    v=np.asarray(samples,dtype=float)
    if v.shape!=(11,7) or not np.isfinite(v).all():return False
    last=v[-4:]  # +28, +32, +36, +40
    jaw=np.abs(last[:,3]-free_jaw)
    return bool(np.all(np.diff(v[:,0])==4) and np.all(v[-5:,4:]==1)
                and np.all(np.diff(v[-5:,2])<-.0005)
                and v[-1,2]-v[0,2]<-.002
                and np.all(np.abs(last[:,1]-v[0,1])<.001)
                and np.max(jaw)<.012 and np.count_nonzero(jaw>.001)>=3)


def pitch_start(q,released,forward,actual,requested):
    a,b,c,d=q[[54,60,62,64]]
    return bool(.025<=released<.056 and .040<forward<.110 and
                -2.90<a<-2.55 and 2.10<b<2.88 and -.71<c<-.54 and abs(d)<.50 and
                .54<=actual<.60 and .54<=requested<.60 and abs(actual-requested)<.030)


class Again:
    def __init__(self,*,pitch_retry=False):
        self.pitch_enabled=pitch_retry
        self.protect_retry=False
        self.review_slide=False
        self.observe_extra=False
        self.confirmed_slide=False
        self.folded=self.late=self.pitch=False
        self.log=[]
        self.samples=[]
        self.first=None
        self.reference=None
        self.rearmed=False
        self.flag=False
        self.started=None
        self.spent=0.
        self.ready=0
        self.closed=False

    def finish(self,t,reason):
        self.log.append(dict(tick=t,action=reason,total=self.spent))
        self.closed=True

    def apply(self,w,obs,previous,row,sample):
        p=w.pressure
        t=w.diag
        # Re-establish the original free-space Z reference once. An unloaded
        # wrist can be tracking below it. Never inherit the old X/Y target.
        if self.rearmed and p is not None and p.phase=='wall':
            self.rearmed=False
            if (self.reference is not None and p.halt is None and w.failed is None
                    and w.sides is None and sample['tick']==t and _fresh(sample)
                    and sample['state']=='held' and w.gate.retained()):
                dz=float(np.clip(self.reference-p.depart[2],0.,.010))
                p.depart[2]+=dz
                self.log.append(dict(tick=t,action='restore_height',step=dz))
        if (self.closed or p is None or w.failed is not None or w.done or w.sides is not None
                or p.halt is not None or p.wall_touch is None or p.phase not in ('dwell','exit')):
            return row
        if sample['tick']!=t:
            self.finish(t,'stale sample')
            return row
        tips,local,root,frame=_measured(obs)
        point=tips[1]
        if p.phase=='dwell':
            age=p.age-4-p.wall_touch
            if age==0:
                self.first=point.copy()
                self.reference=float(p.depart[2])
                if self.pitch_enabled:
                    yaw=heading(R.from_quat(obs['eef_quat'][1]).as_matrix())
                    self.folded=folded_at_dwell(obs['joint_pos'],yaw)
                    self.observe_extra=bool(self.review_slide and self.protect_retry
                                            and further_fold(obs['joint_pos'],yaw))
            if age<=28 or ((self.folded or self.observe_extra) and age<=40):
                self.samples.append(observation(sample,point))
            if age==28 and self.first is not None:
                self.flag=lateral_slip(self.samples,p.side_load)
                self.log.append(dict(tick=t,action='observe',slide=self.flag,
                    lateral=float(point[1]-self.first[1]),free_jaw=float(p.side_load)))
            if age==40 and self.observe_extra and self.first is not None:
                # The extra posture always requires the complete late evidence,
                # even when the original 28-tick rule saw an early slide.
                self.confirmed_slide=bool(persistent_at_40(self.samples,p.side_load)
                    and self.samples[7][2]-self.samples[0][2]<-.002)
                self.log.append(dict(tick=t,action='slide_review',slide=self.confirmed_slide))
            if age==40 and self.folded and not self.flag:
                self.late=persistent_at_40(self.samples,p.side_load)
                if self.late and self.protect_retry:
                    # Ignore a slide that began only very late in an otherwise
                    # stationary dwell. Preserve the original loaded interval.
                    self.late=bool(self.samples[7][2]-self.samples[0][2]<-.002)
                self.log.append(dict(tick=t,action='late_observe',slide=self.late))
            return row
        if not (self.flag or self.late or self.confirmed_slide) or self.first is None:return row
        # The previous command must be a held, stationary-base pose. Do not
        # override another withdrawal correction or a grip or pose veto.
        q=obs['joint_pos']
        x=float(self.first[0]-point[0])
        left=float(point[0]-p.depart[0])
        jaw=float(sample['angle'])
        h=float(point[2]-p.bottom)
        now=R.from_quat(obs['eef_quat'][1]).as_matrix()
        goal=R.from_quat(previous[10:14])
        desired=frame@goal.as_matrix()*[1.,-1.,-1.]
        actual=heading(now)
        request=heading(desired)
        lag=float(np.linalg.norm(local-previous[7:10]))
        angle=float(R.from_matrix(now.T@desired).magnitude())
        clear=bool(_fresh(sample) and sample['state']=='held' and w.gate.retained()
            and abs(jaw-p.side_load)<.003 and abs(jaw-p.load)<.030
            and .064<h<.130 and np.linalg.norm(tips[0]-point)>.285
            and np.linalg.norm(point[:2]-p.origin[:2])<.315
            and .023<x<.103 and .020<left<.111 and lag<.046 and angle<.18
            and np.linalg.norm(row[7:10]-local)<.046 and previous[15]<0 and row[15]<0
            and np.max(np.abs(previous[16:]))<1.e-6 and np.max(np.abs(row[16:]))<1.e-6
            and abs(getattr(w.near,'total',0.))<.001)
        if not clear:
            if self.started is not None:self.finish(t,'unload guard')
            return row
        if self.started is None:
            # The original roll needs its original flag. The two starts are disjoint.
            roll=self.flag and can_start(q,x,left,actual,request)
            self.pitch=bool(not roll and (self.folded or self.confirmed_slide) and lag<.020 and angle<.118
                            and pitch_start(q,x,left,actual,request))
            if not (self.pitch or roll):return row
            self.started=t
            self.log.append(dict(tick=t,action='begin',retreat=x,remaining=left,
                    initial=actual,requested=request,shoulder=float(q[54])))
        if not (-2.908<q[54]<-2.45 and 2.<q[60]<2.89 and -.725<q[62]<-.495 and
                abs(q[64])<.59 and t-self.started<60 and .407<actual<.638 and .41<request<.638):
            self.finish(t,'pose limit')
            return row
        if self.pitch:
            # Four small local -Y rotations, keeping the commanded tip fixed.
            step=float(np.clip(.020-self.spent,0.,.005))
            target,delta=compensate(goal,step)
            if not (np.linalg.norm(delta)<.0011 and
                    np.linalg.norm(previous[7:10]+delta-local)<.020):
                self.finish(t,'pivot lag')
                return row
        else:
            step=permitted_step(actual,request,self.spent)
            target=goal*R.from_rotvec([step,0.,0.])
        result=frame@target.as_matrix()*[1.,-1.,-1.]
        direction=(abs(heading(result)-request)<.001 if self.pitch else request<heading(result)<.607)
        if step>1.e-6 and not (direction and R.from_matrix(now.T@result).magnitude()<.19):
            self.finish(t,'orientation limit')
            return row
        out=row.copy()
        out[7:10]=previous[7:10]+delta if self.pitch else previous[7:10]
        out[10:14]=target.as_quat()
        self.spent+=step
        self.ready=self.ready+1 if (step<.001 and .55<actual<.61 and
                abs(actual-request)<.030 and lag<.015 and angle<.118) else 0
        self.log.append(dict(tick=t,action='pitch' if self.pitch else 'roll',step=step,measured=actual,
                         requested=request,translation_lag=lag,shoulder=float(q[54])))
        if self.ready>=3 and self.spent>.010:
            # A second pass has to establish a NEW contact. The original
            # observation may never satisfy the second handoff.
            p.wall=p.wall_touch=None
            p.phase='settle'
            p.clear=p.age-24
            p.press=p.still=p.good=w.settled=0
            w.departure.since=None
            w.departure.history.clear()
            w._stage('unloaded_turn_complete')
            self.rearmed=True
            if self.protect_retry and w.near is not None:w.near.hold_on_load=True
            self.finish(t,'rearm')
        return out


def install(w,*,pitch_retry=False):
    if hasattr(w,'press_retry'):raise ValueError('one retry controller per episode')
    w.press_retry=Again(pitch_retry=pitch_retry)
    base=w._command
    def cmd(obs,prev,sample):
        row=base(obs,prev,sample)
        return w.press_retry.apply(w,obs,prev,row,sample)
    w._command=cmd
    return w

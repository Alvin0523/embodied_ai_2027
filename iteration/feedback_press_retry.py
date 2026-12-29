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


def little_link_response(history,origin):
    """Exclude grasps with delayed finger loading as the first press ends."""
    a=np.asarray(history,dtype=float)
    if a.ndim!=2 or a.shape[1]!=5:return False
    a=a[(a[:,0]>=origin-32)&(a[:,0]<=origin+56)]
    if (len(a)!=23 or not np.all(a[:,0]==np.arange(origin-32,origin+57,4))
            or not np.isfinite(a).all() or not np.all(a[:,-1]==1)):return False
    # Subtract the pre-contact linkage position separately for each finger.
    link=a[:,1:4]
    load=np.linalg.norm(link-np.median(link[:4],axis=0),axis=1)
    return bool(np.median(load[8:12])<.002 and np.max(load[-5:])<.004)


def free_pitch_posture(q,actual,request):
    """Extended elbow with little remaining outward wrist travel."""
    a,b,c,d=q[[54,60,62,64]]
    return bool(-.65<a<.40 and 2.15<b<2.88 and -.742<c<-.705 and abs(d)<.65
                and .28<actual<.64 and .28<request<.68 and abs(actual-request)<.06)


def pivot_about_world_y(goal,frame,step):
    """Rotate around the observed wall tangent, retaining the commanded tip."""
    if not 0.<=step<=.005:raise ValueError('pivot step')
    old=goal.as_matrix()
    increment=R.from_rotvec([0.,step,0.]).as_matrix()
    target=frame.T@increment@frame@old
    return R.from_matrix(target),.21*(target[:,0]-old[:,0])


class UnloadedPitch:
    """Small free-space correction, only after the ordinary withdrawal."""

    def __init__(self,t,point,*,shaft_roll=False):
        self.shaft_roll=shaft_roll
        self.start=t
        self.last=point.copy()
        self.atrest=self.ready=0
        self.rotation=None
        self.total=0.
        self.last_tick=t-4
        self.z_lag=None

    def command(self,owner,w,previous,row,t,frame,local,point,now,goal,lag,angle):
        def reject(reason):
            owner.finish(t,reason)
            return row
        if t-self.start>=60 or t-self.last_tick!=4:
            return reject('pivot time limit')
        self.last_tick=t
        motion=float(np.linalg.norm(point-self.last))
        self.last=point.copy()
        if lag>=.021 or angle>=.105:
            return reject('excess pivot lag')
        if self.rotation is None:
            # The last retreat set-point can be 13 mm behind the measured tip.
            # First let the arm follow it before interpreting any pitch change.
            offset=frame@(previous[7:10]-local)
            z=float(offset[2])
            # The extended wrist can hold a stationary vertical offset.
            # Require the same two settled measurements, with a tighter
            # horizontal error and very little change in vertical load.
            stationary=(self.z_lag is not None and .006<=lag<.009
                and np.linalg.norm(offset[:2])<.004 and .005<z<.008
                and abs(z-self.z_lag)<.00015 and motion<.0012 and angle<.020)
            self.z_lag=z
            self.atrest=self.atrest+1 if (lag<.006 and motion<.0015) or stationary else 0
            if self.atrest<2:
                owner.log.append(dict(tick=t,action='settling',motion=motion,lag=lag,
                                      xy=float(np.linalg.norm(offset[:2])),z=z,ready=self.atrest))
                if t-self.start>=24:return reject('withdrawal still moving')
                return previous.copy()
            self.rotation=now.copy()
            self.origin=point.copy()
        if self.shaft_roll:
            return self.turn(owner,w,previous,row,t,frame,point,now,goal,lag,angle,motion)
        observed=R.from_matrix(now@self.rotation.T).as_rotvec()
        drift=float(np.linalg.norm(point-self.origin))
        if drift>.004 or np.linalg.norm(observed[[0,2]])>.024 or not -.008<observed[1]<.036:
            return reject('pivot drift')
        step=float(np.clip(.020-self.total,0.,.005))
        rotation,delta=pivot_about_world_y(goal,frame,step)
        out=previous.copy()
        out[7:10]+=delta
        out[10:14]=rotation.as_quat()
        if np.linalg.norm(delta)>.001051 or np.linalg.norm(out[7:10]-local)>.020:
            return reject('pivot displacement')
        self.total+=step
        owner.spent=self.total
        good=(step<1.e-6 and .008<observed[1]<.032 and motion<.0015 and
              lag<.009 and angle<.080 and drift<.0035)
        self.ready=self.ready+1 if good else 0
        owner.log.append(dict(tick=t,action='free_pitch',step=step,observed=float(observed[1]),
                              drift=drift,lag=lag,angle=angle,ready=self.ready))
        if self.ready>=3:
            w.near.keep_unloaded_pose=True
            owner.rearm(w,t)
        return out

    def turn(self,owner,w,previous,row,t,frame,point,now,goal,lag,angle,motion):
        """Roll only about the unloaded shaft. Keep the accepted wrist centre."""
        def reject(reason):
            owner.finish(t,reason)
            return row
        observed=R.from_matrix(self.rotation.T@now).as_rotvec()
        drift=float(np.linalg.norm(point-self.origin))
        actual=heading(now)
        desired=frame@goal.as_matrix()*[1.,-1.,-1.]
        request=heading(desired)
        if (not np.isfinite(np.r_[observed,actual,request,drift,lag,angle]).all()
                or drift>.004 or np.linalg.norm(observed[1:])>.024
                or not -.008<observed[0]<.106 or not .28<actual<.565
                or not .28<request<.555 or lag>=.020 or angle>=.080):
            return reject('shaft roll drift')
        if not self.total and max(actual,request)>=.50:
            return reject('shaft already turned')
        step=float(np.clip(min(.09-self.total,.55-request),0.,.020))
        target=goal*R.from_rotvec([step,0.,0.])
        after=frame@target.as_matrix()*[1.,-1.,-1.]
        if (step>1.e-6 and not (request<heading(after)<.555
                and R.from_matrix(now.T@after).magnitude()<.080)):
            return reject('shaft roll limit')
        out=previous.copy()
        out[10:14]=target.as_quat()
        self.total+=step
        owner.spent=self.total
        good=(step<.0001 and .50<actual<.56 and abs(actual-request)<.025
              and .035<observed[0]<.104 and lag<.009 and angle<.040
              and motion<.0015 and drift<.0035)
        self.ready=self.ready+1 if good else 0
        owner.log.append(dict(tick=t,action='free_roll',step=step,measured=float(actual),
            requested=float(heading(after)),observed=float(observed[0]),drift=drift,lag=lag,
            angle=angle,ready=self.ready))
        if self.ready>=3:
            w.near.keep_unloaded_pose=True
            owner.rearm(w,t)
        return out


def pad_slide(history,samples,t,reference):
    """Corroborate a folded-arm slip after unloading has begun.

    Use only wrist marker area, grip, lateral tip motion and finger linkage
    strain. Check for delayed loading through 56 ticks. This is a request to
    use the existing withdrawal checks, never a direct movement command.
    """
    if len(history)<23 or len(samples)!=11:return False
    a=np.asarray(history[-23:],float)
    b=np.asarray(samples,float)
    if (a.shape!=(23,6) or b.shape!=(11,7) or not np.isfinite(a).all()
            or not np.isfinite(b).all() or not np.isfinite(reference)
            or not np.array_equal(a[:,0],np.arange(t-88,t+1,4))
            or not np.array_equal(b[:,0],np.arange(t-56,t-15,4))
            or not np.all(a[:,4]==1) or not np.all(b[:,4:]==1)
            or not np.all((a[:,5]>400)&(a[:,5]<1050))):
        return False
    load=np.linalg.norm(a[:,1:4]-np.median(a[:4,1:4],axis=0),axis=1)
    area_loss=np.median(a[3:7,5])-np.median(a[14:17,5])
    drift=b[:,2]-b[0,2]
    jaw=b[7:,3]-reference
    return bool(np.median(load[8:13])<.002 and np.max(load[15:])<.004
                and area_loss>25. and drift[7]<-.002 and drift[10]<drift[7]
                and np.all(np.abs(b[7:,1]-b[0,1])<.001)
                and np.all((jaw>.0008)&(jaw<.005)))


class Again:
    def __init__(self,*,pitch_retry=False):
        self.pitch_enabled=pitch_retry
        self.protect_retry=False
        self.finger_clearance=False
        self.free_pitch=None
        self.links=[]
        self.light=False
        self.review_slide=False
        self.shear_check=False
        self.wall_pivot=False
        self.shear_pose=False
        self.pad_history=[]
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

    def rearm(self,w,t):
        # A second pass has to establish a NEW contact. The original
        # observation may never satisfy the second handoff.
        p=w.pressure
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

    def apply(self,w,obs,previous,row,sample):
        p=w.pressure
        t=w.diag
        clearance=self.finger_clearance or getattr(self,'free_roll',False)
        if (self.shear_check and self.protect_retry and not self.closed and p is not None
                and p.phase in ('wall','dwell','exit') and w.sides is None):
            q=obs['joint_pos']
            marker=sample.get('detection')
            valid=bool(sample['tick']==t and _fresh(sample) and sample['state']=='held'
                       and w.gate.retained() and marker is not None and len(marker)==3)
            self.pad_history.append((t,float(q[70]+q[72]),float(q[69]-q[76]),float(q[71]+q[75]),
                                     int(valid),float(marker[2]) if valid else 0.))
            self.pad_history=self.pad_history[-23:]
            if (self.shear_pose and p.wall_touch is not None and p.phase=='exit'
                    and p.age-4-p.wall_touch==56):
                weak=pad_slide(self.pad_history,self.samples,t,p.side_load)
                self.log.append(dict(tick=t,action='pad_slide',requested=weak))
                if weak:self.confirmed_slide=True
        if (clearance and p is not None and not self.closed and
                p.phase in ('wall','dwell','exit') and w.sides is None):
            q=obs['joint_pos']
            valid=bool(sample['tick']==t and _fresh(sample) and sample['state']=='held'
                       and w.gate.retained())
            self.links.append((t,float(q[70]+q[72]),float(q[69]-q[76]),
                               float(q[71]+q[75]),int(valid)))
            self.links=self.links[-32:]
            if p.wall_touch is not None and p.age-4-p.wall_touch==56:
                self.light=little_link_response(self.links,t-56)
                if self.flag:self.log.append(dict(tick=t,action='finger_load',weak=self.light))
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
                    self.shear_pose=bool(self.shear_check and self.protect_retry
                                         and further_fold(obs['joint_pos'],yaw))
                    self.observe_extra=bool(self.review_slide and self.protect_retry
                                            and further_fold(obs['joint_pos'],yaw))
            if age<=28 or ((self.folded or self.observe_extra or self.shear_pose) and age<=40):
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
        if clearance and self.flag and self.light and w.near is not None:
            pose=free_pitch_posture(q,actual,request)
            shaft=bool(getattr(self,'free_roll',False) and max(actual,request)<.50)
            if (self.started is None and (self.finger_clearance or shaft)
                    and pose and .029<x<.055 and .040<left<.11
                    and lag<.021 and angle<.105 and abs(w.near.total)<1.e-6):
                self.started=t
                self.free_pitch=UnloadedPitch(t,point,shaft_roll=shaft)
                self.log.append(dict(tick=t,action='free_start',retreat=x,remaining=left))
            if self.free_pitch is not None:
                if not (pose and x>.025 and left>.024 and abs(w.near.total)<1.e-6):
                    self.finish(t,'pivot clearance')
                    return row
                return self.free_pitch.command(self,w,previous,row,t,frame,local,point,now,goal,lag,angle)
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
        if (self.pitch and self.wall_pivot and self.shear_check and
                self.protect_retry and self.confirmed_slide):
            # A free local pitch can be undone by the usual tilt correction
            # when approaching again. Measure a settled pivot in the wall
            # frame, and retain it for just this second approach.
            if (w.near is None or abs(w.near.total)>=1.e-6 or lag>=.020 or angle>=.105
                    or not np.isfinite(np.r_[point,now.ravel(),request,actual]).all()):
                self.finish(t,'folded pivot clearance')
                return row
            if self.free_pitch is None:
                self.free_pitch=UnloadedPitch(t,point)
                self.log.append(dict(tick=t,action='wall_pivot',retreat=x,remaining=left))
            return self.free_pitch.command(self,w,previous,row,t,frame,local,point,now,goal,lag,angle)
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
            self.rearm(w,t)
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

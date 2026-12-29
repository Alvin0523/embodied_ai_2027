"""Refine pressure evidence and transfer residual alignment to the arm on real base stalls."""
import numpy as np
from collections import deque
from hybrid_wipe_v3 import AlignedSides

class AdaptiveSides(AlignedSides):
    strict=True
    stall=True
    def start(self,t,p):
        self.movement=deque(maxlen=8)
        self.switched=False
        super().start(t,p)

    def align(self,t,p,local,target):
        d=self.base_target-self.root[:2]
        gap=np.linalg.norm(d)
        self.movement.append(self.root[:2].copy())
        # A large command with no measured progress makes forward driving
        # counterproductive. Try only a reachable residual from that pose.
        if (self.stall and not self.switched and len(self.movement)==8 and .014<gap<.13
            and np.max(np.linalg.norm(np.array(self.movement)-self.root[:2],axis=1))<.003
            and d[1]>.010 and d[1]>abs(d[0]) and self.body_step<.0018):
            local_goal=local+self.frame.T@np.r_[self.entry-p[:2],self.height-p[2]]
            if .18<local_goal[0]<.78 and -.54<local_goal[1]<.22:
                self.switched=True
                self.faces[-1].update(wheel_stall=t,remaining_m=float(gap))
                self.base_target=self.root[:2].copy()
                print('Measured stall, residual to arm',t,round(gap,4),local_goal,flush=True)
        return super().align(t,p,local,target)

    def advance(self,t,p,local,target,sample):
        prev=self.phase
        moved=p-self.last
        out=super().advance(t,p,local,target,sample)
        if (not self.strict or prev!='approach' or self.phase not in ('contact','approach')
            or self.halt is not None or self.missing or not self.gate.retained()):return out
        n=self.normal
        distance=float((p[:2]-self.origin[:2])@n)
        speed=float(moved[:2]@n)
        load=abs(sample['angle']-self.side_load)
        lag=float((self.frame@(target-local))[:2]@n)
        if self.phase=='contact':
            if speed>.00025 and load<.0013:
                self.phase='approach'
                self.still=0
                f=self.faces[-1]
                f.update(contact=None,rejected=f.get('rejected',0)+1)
            else:
                self.faces[-1].update(observed_step_m=speed,observed_shift=load)
                return out
        # When the tip continues advancing despite a slow drive, do not call
        # this a contact. Let compliance build without exceeding the rate bound.
        if distance>.218 and .00025<speed<.002 and lag<.005 and load<.0013:
            lead=.0048
            forward=float((self.frame@(out-local))[:2]@n)
            change=self.frame.T@np.r_[n*max(0.,lead-forward),0.]
            out=target+np.clip(out+change-target,-self.rate,self.rate)
        return out

class PressureSides(AdaptiveSides):
    stall=False

class WheelSides(AdaptiveSides):
    strict=False

def shallow(face,depth,progress,speed,lag,shift):
    """Keep verifying moving approaches with a weak steady jaw offset."""
    early=(face=='y_pos' and depth<.248) or (face=='y_neg' and depth<.257)
    return bool(early and progress>.00044 and speed>.00026 and lag<.0075 and shift<.0035)

def free_moving(face,readings,progress,speed,lag,shift):
    # A static jaw bias can persist under essentially free motion. This
    # check never increases pressure, or changes the absolute travel cap.
    return bool(face=='y_neg' and len(readings)==5 and min(progress,speed)>.0009
                and abs(lag)<.004 and shift<.0035 and np.ptp(readings[:,2])<.0005)

def advancing_unloaded(readings,samples):
    """Check motion over five consecutive commands with six consistent grip readings."""
    if len(samples)<6 or len(readings)!=5:return False
    r=samples[-6:]
    if not all(v.get('fresh') and v.get('aligned') and v.get('state')=='held'
               and v.get('detection') is not None for v in r):return False
    g=np.asarray([(v.get('tick',np.nan),v.get('angle',np.nan)) for v in r],float)
    m=np.asarray(readings,float)
    if m.shape!=(5,3) or not np.isfinite(m).all() or not np.isfinite(g).all():return False
    speed,lag,shift=m.T
    return bool(np.all(np.diff(g[:,0])==4) and np.ptp(g[:,1])<.00018 and
                speed.min()>.00033 and np.median(speed)>.00052 and speed[-1]>.00042 and
                .003<lag.min() and lag.max()<.0075 and np.max(np.abs(shift))<.003)


def defer_touch(face,t,depth,readings,samples):
    """Only continue normal free travel while the contact evidence is a static bias."""
    if (face['face']!='y_pos' or face.get('prior_press') or face.get('approach') is None
            or not 20<=t-face['approach']<500 or not .218<depth<.295
            or not 0<=t-face.get('glide_start',t)<124
            or not 0<=depth-face.get('glide_depth',depth)<.025
            or not advancing_unloaded(readings,samples)):return False
    face.setdefault('glide_start',t)
    face.setdefault('glide_depth',depth)
    face.update(glide_last=t,glide_rejections=face.get('glide_rejections',0)+1)
    return True


def steady_surface(history):
    # Require sustained resistance, a stationary tip and an undisturbed
    # grip over more than half a second. Never initiate a press from here.
    if len(history)!=8:return False
    a=np.asarray(history)
    return bool(a.shape==(8,6) and np.isfinite(a).all() and
                np.all(np.diff(a[:,0])==4) and np.min(a[:,1])>.244 and
                np.all(np.ptp(a[:,1:4],axis=0)<[.0015,.003,.005]) and
                np.min(a[:,4])>.0025 and np.max(a[:,4])<.008 and
                np.max(a[:,5])<.003)

class ContactSides(AdaptiveSides):
    """Regulate the incremental load from how much the wrist actually advanced."""
    free_gain=.49
    def start(self,t,p):
        super().start(t,p)
        self.accepted_at=None
        self.seen=0
        self.contact_motion=deque(maxlen=5)
        self.far_samples=deque(maxlen=8)
        self.height_hold=None

    def advance(self,t,p,local,target,sample):
        before=self.phase
        last=self.last.copy()
        out=super().advance(t,p,local,target,sample)
        if before not in ('approach','contact') or self.halt is not None or self.missing or not self.gate.retained():return out
        if self.phase not in ('approach','contact'):return out
        f=self.faces[-1]
        n=self.normal
        depth=float((p[:2]-self.origin[:2])@n)
        speed=float((p[:2]-last[:2])@n)
        lag=float((self.frame@(target-local))[:2]@n)
        shift=abs(float(sample['angle']-self.side_load))
        if (getattr(self,'confirm_plateau',False) and f['face']=='x_neg' and
                sample['fresh'] and sample['aligned'] and sample['state']=='held'):
            tangent=float((p[:2]-self.center)@self.tangent)
            self.far_samples.append((t,depth,tangent,p[2],lag,shift))
        self.contact_motion.append([speed,lag,shift])
        data=np.asarray(self.contact_motion)
        # Track commanded displacement, measured tip progress and load
        # change. Reduce pressure as the surface starts to resist motion.
        effort=float(np.median(data[-3:,1]))
        progress=float(np.median(data[-3:,0]))
        if depth>.218:
            if self.phase=='contact' and self.accepted_at is None:
                seen=(depth>.257 and progress<.00025 and effort>.0025 and speed<.00045) or (shift>.0013 and depth>.235)
                if (not seen and f.get('rejected',0)>=5 and steady_surface(self.far_samples)
                        and self.far_samples[-1][0]==t):
                    seen=True
                    f['stationary_support']=t
                moving=(getattr(self,'sense_y',False) and t-self.stage<508 and
                        (shallow(f['face'],depth,progress,speed,lag,shift) or
                         (getattr(self,'sense_plateau',False) and depth<.30 and
                          free_moving(f['face'],data,progress,speed,lag,shift))))
                if (not moving and getattr(self,'glide',False) and t-self.stage<500 and
                        defer_touch(f,t,depth,data,self.gate.samples)):
                    moving=True
                if moving:f['moving_rejected']=f.get('moving_rejected',0)+1
                if moving or (not seen and shift<.003 and lag<.0085):
                    self.phase='approach'
                    self.still=0
                    f.update(contact=None,rejected=f.get('rejected',0)+1)
                else:
                    self.accepted_at=t
                    f.update(estimated_lag=effort,estimated_progress=progress)
            if self.phase=='approach' and shift<.003 and lag<.008:
                request=np.clip(.0060+(.0014-progress)*self.free_gain,.0045,.0075)
                lead=(self.frame@(out-local))[:2]@n
                out=target+np.clip(out-target+self.frame.T@np.r_[n*(request-lead),0.],-self.rate,self.rate)
            if self.phase=='contact' and shift<.002 and lag<.006:
                lead=(self.frame@(out-local))[:2]@n
                out=target+np.clip(out-target+self.frame.T@np.r_[n*max(0.,.0045-lead),0.],-self.rate,self.rate)
        # Stop chasing a sinking measured pose at long reach. Support height
        # with a bounded correction in command space. Do not push horizontally
        # when a large vertical tracking error is unresolved.
        dz=self.height-p[2]
        if abs(dz)>.005:
            move=self.frame@(out-target)
            move[2]=np.clip(dz*.29,-self.rate,self.rate)
            if abs(dz)>.02:move[:2]*=.12
            out=target+np.clip(self.frame.T@move,-self.rate,self.rate)
        return out

class SoftSides(ContactSides):
    free_gain=.15
    def start(self,t,p):
        super().start(t,p)
        if self.phase=='align' and self.faces[-1]['face']=='y_pos':
            # Do not use a retreat of the same extent in all poses. Place
            # the arm closer to the shoulder's comfortable lateral envelope.
            self.base_target[0]=np.clip(self.entry[0]-.19,self.base0[0]-.54,self.base0[0]+.12)
            self.path=self.base_target-self.root[:2]
            self.faces[-1].update(root_delta=self.path.tolist())

class ReachSides(ContactSides):
    focus='shoulder'
    def start(self,t,p):
        super().start(t,p)
        if self.phase!='align':return
        key=self.faces[-1]['face']
        if key not in ('x_neg','y_pos'):return
        fit=self.fit[key]
        if key=='x_neg':
            # The edge of the local lateral workspace is a possible
            # kinematic stop. Try the lower-quartile demonstration posture.
            requested=np.array([fit['local'][1][0],fit['local'][0][1]])
            if self.focus=='tangent':
                self.center=self.origin[:2]-self.tangent*fit['tangent'][2]
                self.entry=self.center+.155*self.normal
            elif self.focus=='tight':
                requested[1]-=.040
            goal=self.center+self.normal*fit['depth'][2]
        else:
            requested=np.array([fit['local'][2][0],fit['local'][1][1] if self.focus=='tangent' else -.19])
            self.center=self.origin[:2]-self.tangent*fit['tangent'][2]
            self.entry=self.center+.155*self.normal
            goal=self.center+self.normal*fit['depth'][1]
        desired=goal-self.frame[:2,:2]@requested
        limit=np.clip(desired-self.base0[:2],[-.55,-.18],[.12,.17])
        self.base_target=self.base0[:2]+limit
        self.base_target[1]=min(self.base_target[1],self.origin[1]-.365)
        self.path=self.base_target-self.root[:2]
        self.faces[-1].update(root_delta=self.path.tolist(),target_tip=self.entry.tolist(),
                             workspace_goal=requested.tolist())

class OffsetSides(ReachSides):
    focus='tangent'

class TightSides(ReachSides):
    focus='tight'

def install(agent,variant,*,shift_approach=False):
    if shift_approach and variant!='verified':
        raise ValueError('free approach comparison needs the verified contact checks')
    if variant in ('supported','verified','motion','soft_load'):
        from feedback_pressure_window import install as guarded
        w=guarded(install(agent,'travel_retry' if shift_approach else 'repress'),far_only=True)
        if shift_approach:w.side_factory.first_pass_only=True
        w.side_factory.load_only=True
        w.side_factory.link_check=(variant in ('verified','motion','soft_load'))
        w.side_factory.motion_check=(variant in ('motion','soft_load'))
        w.side_factory.soft_contact=(variant=='soft_load')
        w.floor_response.check_impulse=(variant=='soft_load')
        w.press_retry.protect_retry=True
        return w
    if variant in ('pressure_window','responsive'):
        from feedback_pressure_window import install as guarded
        return guarded(install(agent,'travel_retry' if variant=='responsive' else 'travel'))
    if variant in ('repress','travel_retry'):
        from feedback_press_retry import install as retry
        return retry(install(agent,'coordinated' if variant=='repress' else 'travel'))
    if variant in ('support','dwell','both','relief','bridge','egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel'):
        from feedback_contact_control import install as assist
        return assist(agent,variant)
    if variant in ('swing','flex','combined'):
        from feedback_tilt import install as angles
        from feedback_turn import install as solve
        return solve(angles(agent,'retain' if variant=='combined' else 'tilt'),'swing' if variant=='combined' else variant)
    if variant in ('tilt','light','deep','retain','steady','corridor','edge','incline'):
        from feedback_tilt import install as angles
        return angles(agent,variant)
    agent.side_factory={'reach':ReachSides,'offset':OffsetSides,'tight':TightSides,'probe':ContactSides,'soft':SoftSides,'adaptive':AdaptiveSides,'pressure':PressureSides,'wheel':WheelSides}[variant]
    return agent

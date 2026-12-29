"""Variants for the last loaded press. No simulator data at inference."""
import numpy as np
from collections import deque
from feedback_tilt import Edge,install as tilt
class FinishEdge(Edge):
    def start(self,t,p):
        super().start(t,p)
        if self.phase!='raise' and self.faces[-1]['face']=='y_pos':
            # Unload once stable support comfortably exceeds half a second.
            # All retreat, force and retention checks stay in place.
            self.hold_ticks=48
            self.faces[-1]['dwell_requested']=self.hold_ticks

def supported(history):
    """At least 0.56 s of continuous measured contact with bounded deflection."""
    if len(history)!=8:return False
    a=np.asarray(history)
    return bool(np.isfinite(a).all() and np.all(np.diff(a[:,0])==4) and
            np.min(a[:,1])>.245 and np.all(np.ptp(a[:,1:4],axis=0)<[.003,.004,.008]) and
            np.all(a[:,4]>.0015) and np.max(a[:,4])<.010 and
            np.max(a[:,5])<.011 and np.min(a[:,6])>0.)

class Relief(Edge):
    def start(self,t,p):
        super().start(t,p)
        self.contact_history=deque(maxlen=8)
    def advance(self,t,p,local,target,sample):
        if self.phase=='contact' and self.faces[-1]['face']=='y_pos':
            f=self.faces[-1]
            lag=self.frame@(target-local)
            normal=float(lag[:2]@self.normal)
            shift=abs(float(sample['angle']-self.side_load))
            depth=float((p[:2]-self.origin[:2])@self.normal)
            tangent=float((p[:2]-self.center)@self.tangent)
            retained=sample['fresh'] and sample['aligned'] and sample['state']=='held' and self.gate.retained()
            self.contact_history.append((t,depth,tangent,p[2],normal,shift,int(retained)))
            # Never stay on the wall under excess pressure. Unload at once
            # if grip load approaches the stop after sustained support. Use
            # the normal retreat and six measured clearance checks.
            if (shift>=.004 or normal>=.0085 or t-f['contact']>=56) and t-f['contact']>=32 and supported(self.contact_history):
                self.hold_ticks=t-f['contact']
                f.update(dwell_requested=self.hold_ticks,load_release=shift,
                         release_lag=normal,sustained_ticks=28)
        else:self.contact_history=deque(maxlen=8)
        return super().advance(t,p,local,target,sample)

class Withdraw(Relief):
    """Use the earlier 32-tick withdrawal on the far X wall."""
    def start(self,t,p):
        super().start(t,p)
        if self.phase!='raise' and self.faces[-1]['face']=='x_neg':
            self.hold_ticks=32
            self.faces[-1]['dwell_requested']=32

def request_room(joint,shift,relative,local,age,load,adaptive=False):
    """Gain base-to-wrist separation when joint 54 has little motion left."""
    if not np.isfinite(np.r_[joint,shift,relative,local,age,load]).all():return None
    if min(.299-joint,joint+2.917)>=.115 or not -2.930<joint<.310:return None
    if not (0<=age<=380 and abs(load)<.017 and .20<local[0]<.735):return None
    if np.linalg.norm(shift)>.54 or np.linalg.norm(relative)<.14:return None
    size=trim(age,min(.299-joint,joint+2.917)) if adaptive else .047
    delta=np.array([-size,0.])
    if (shift+delta)[0]<-.536 or np.linalg.norm(shift+delta)>.554:return None
    return delta


class ReachReserve(Withdraw):
    """Move once, after clearing the pedestal and before pressing the far wall."""
    def start(self,t,p):
        super().start(t,p)
        self.changed=False
        self.obs_joint=None
    def prepare(self,obs,prev):
        self.obs_joint=float(obs['joint_pos'][54])
        return super().prepare(obs,prev)
    def align(self,t,p,local,target):
        before=self.stage
        a=super().align(t,p,local,target)
        if (self.phase!='approach' or self.halt is not None or self.changed or
           self.faces[-1]['face']!='y_pos' or self.obs_joint is None):return a
        sample=self.gate.samples[-1]
        if not (sample['fresh'] and sample['aligned'] and sample['state']=='held' and self.gate.retained()):return a
        shift=request_room(self.obs_joint,self.root[:2]-self.base0[:2],p[:2]-self.origin[:2],
                         local,t-before,float(sample['angle']-self.load),getattr(self,'adaptive',False))
        if shift is None:return a
        if (getattr(self,'deep_margin',False) and t-before<=340 and
                min(.299-self.obs_joint,self.obs_joint+2.917)<.069):
            expanded=shift-np.array([.014,0.])
            nxt=self.root[:2]-self.base0[:2]+expanded
            if nxt[0]>=-.536 and np.linalg.norm(nxt)<=.554:shift=expanded
        # A second alignment uses the unchanged world entry point. Retain
        # the first start tick to share the original timeout and load limits.
        self.changed=True
        self.stage=before
        self.phase='align'
        self.align_base=self.root[:2].copy()
        self.align_tip=p[:2].copy()
        self.path=shift
        self.base_target=self.align_base+shift
        self.excursion=np.zeros(2)
        self.good=0
        self.braked=False
        self.movement.clear()
        self.faces[-1].update(approach=None,realign=t,bound_q=self.obs_joint,correction=shift.tolist())
        return a

class ConfirmMotion(ReachReserve):
    sense_y=True
class OnlyMotion(Withdraw):
    sense_y=True

def trim(progress,margin):
    # ~2.2 radians joint relief per metre of measured base motion, with
    # 10 mm allowed for normal braking. Use only the bounded extra step.
    if not np.isfinite([progress,margin]).all() or progress>348:return .047
    return float(np.clip(.010+(.19-margin)/2.2,.047,.082))

def lift_grace(height,history):
    return (len(history)==21 and history[-1][0]-history[0][0]==80 and
            history[-1][1]-history[0][1]>=.006 and height-history[-1][1]<=.015)

class Margin(ConfirmMotion):
    adaptive=True
    finish_streak=True
    def start(self,t,p):
        super().start(t,p)
        self.climb_log=deque(maxlen=21)
    def advance(self,t,p,local,target,sample):
        if self.phase=='raise':
            self.climb_log.append((t,float(p[2])))
            goal=max(self.height+.26,self.origin[2]+.225)-.017
            if (self.raise_timeout==1112 and 1108<=t-self.stage<=1116
                  and sample['state']=='held' and sample['fresh'] and sample['aligned']
                  and self.gate.retained() and lift_grace(goal,self.climb_log)):
                self.raise_timeout+=160
                self.faces[-1].update(extra_lift=t,remaining=goal-float(p[2]))
        return super().advance(t,p,local,target,sample)

def stable_load(last):
    if len(last)<5:return False
    return bool(all(s['fresh'] and s['aligned'] and s['state']=='held' for s in last)
            and np.all(np.diff([s['tick']for s in last])==4)
            and np.ptp([s['angle']for s in last])<=.003)


def release_vibration(side,t,p,local,target):
    """One small lift before a stopped, visibly held transfer.

    This starts only after the usual ten waits are exhausted. Keep the
    wrist centre over the same horizontal point. The original entry and
    five-reading grip checks still have to pass at the original target.
    """
    f=side.faces[-1]
    g=side.gate.samples[-10:]
    if not (len(g)==10 and f.get('face') in ('x_neg','y_neg') and
            side.gate.retained() and side.halt is None and not side.missing
            and all(x['fresh'] and x['aligned'] and x['state']=='held' for x in g)
            and np.all(np.diff([x['tick']for x in g])==4)
            and g[-1]['tick']==side._finger_tick):return None
    a=np.array([v['angle'] for v in g],float)
    lag=side.frame@(target-local)
    d=p[:2]-side.origin[:2]
    depth=float(d@side.normal)
    if (not np.isfinite(np.r_[a,p,lag,target,side.body_step,side.load,side.height]).all()
            or np.max(np.abs(a-side.load))>=.022 or np.ptp(a)>=.022
            or not (.136<depth<.177 and .16<np.linalg.norm(d)<.27)
            or not .060<p[2]-side.floor<.20 or abs(p[2]-side.height)>.014
            or np.linalg.norm(p[:2]-side.entry)>=.013 or side.body_step>=.002
            or side.v.any() or np.linalg.norm(lag[:2])>=.006 or abs(lag[2])>.014):
        return None
    rec=f.get('entry_relief')
    if rec is None:
        if stable_load(g[-5:]):return None
        rec=dict(start=t,z=float(p[2]),span=float(np.ptp(a)),lift=0.,
                 returning=False,peak=0.,commands=0)
        f['entry_relief']=rec
        side.entry_hold=target.copy()
    age=t-rec['start']
    up=float(p[2]-rec['z'])
    drift=side.frame@(target-side.entry_hold)
    if (age>=100 or age<0 or not -.002<up<.006 or np.linalg.norm(drift[:2])>.0004
            or abs(drift[2]-rec['lift'])>.0004):return None
    rec['peak']=max(rec['peak'],up)
    # The gripper remains closed. Increase vertical clearance only while
    # the load varies, then return to the previous wrist target once.
    quiet=stable_load(g[-5:])
    if up>=.0025 or rec['lift']>=.003-1.e-8 or quiet or age>=32:
        rec['returning']=True
    if rec['returning']:
        z=max(0.,rec['lift']-.00075)
    else:
        if lag[2]>.011:return None
        z=min(.003,rec['lift']+.00075)
    new=side.entry_hold+side.frame.T@np.array([0.,0.,z])
    if np.max(np.abs(new-target))>min(.0012,side.rate):return None
    rec.update(lift=z,commands=rec['commands']+1)
    if rec['returning'] and z==0.:
        rec.setdefault('restored',t)
    return new


class LoadedMargin(Margin):
    """Check that the far-side and near-side arm loads have settled before motion."""
    deep_margin=True
    def align(self,t,p,local,target):
        before=self.stage
        a=super().align(t,p,local,target)
        if self.phase!='approach' or self.halt is not None:return a
        f=self.faces[-1]
        need_load=f['face']=='y_neg' or (getattr(self,'wait_both',False) and f['face']=='x_neg')
        rec=f.get('entry_relief')
        if not need_load:return a
        quiet=stable_load(self.gate.samples[-5:])
        if quiet and rec is None:return a
        if t-before>=568:
            self.stop(t,'unstable entry load')
            return target
        if f.get('wait_load',0)>=10:
            a=release_vibration(self,t,p,local,target) if getattr(self,'settle_entry',False) else None
            if a is None:
                self.stop(t,'unstable entry load')
                return target
            if (quiet and rec is not None and rec.get('restored',t)+20<=t
                    and abs(p[2]-rec['z'])<=.002 and np.linalg.norm(a-target)<.0004):
                rec['settled']=t
                return a
        self.stage=before
        self.phase='align'
        self.good=4
        f.update(approach=None,wait_load=f.get('wait_load',0)+1)
        return a

def free_trim(depth):
    # Finish before the near-contact gate. Smoothstep has zero slope at
    # both ends. The loaded edge retains its measured approach location.
    s=float(np.clip((depth-.174)/.041,0.,1.))
    return .016*s*s*(3.-2.*s)

class CenterPath:
    """Small lateral correction on free travel to the final wall."""
    def moving(self,p,sample,normal):
        return abs(sample['angle']-self.side_load)<.004 and abs(normal)<.008
    def start(self,t,p):
        super().start(t,p)
        self.lateral_bias=0.
    def advance(self,t,p,local,target,sample):
        if (self.phase=='approach' and self.faces[-1]['face']=='y_pos'
              and not (getattr(self,'first_pass_only',False) and self.faces[-1].get('prior_press'))
              and self.halt is None and not self.missing and sample['fresh'] and
              sample['aligned'] and sample['state']=='held' and self.gate.retained()):
            depth=float((p[:2]-self.origin[:2])@self.normal)
            drift=float((self.center-p[:2])@self.tangent)
            normal=float((self.frame@(target-local))[:2]@self.normal)
            if (.174<depth<.218 and abs(drift)<.010 and
                  self.moving(p,sample,normal)):
                step=min(.002,max(0.,free_trim(depth)-self.lateral_bias))
                self.center=self.center+step*self.tangent
                self.lateral_bias+=step
                self.faces[-1].update(lateral_adjustment=self.lateral_bias)
        return super().advance(t,p,local,target,sample)

class CenterMargin(CenterPath,Margin):
    pass

class Balanced(CenterPath,LoadedMargin):
    wait_both=True
    sense_plateau=True
    confirm_plateau=True

class Coordinated(LoadedMargin):
    """Require settled load on both sides and confirm a stationary contact."""
    wait_both=True
    sense_plateau=True
    confirm_plateau=True
    deep_margin=False

class Travel(CenterPath,Coordinated):
    """Keep the loaded pressure envelope unchanged. No motion during stalls."""
    def moving(self,p,sample,normal):
        forward=float((p[:2]-self.last[:2])@self.normal)
        return abs(sample['angle']-self.side_load)<.002 and abs(normal)<.0085 and forward>.001

def install(agent,variant):
    assert variant in ('support','dwell','both','relief','bridge','egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel')
    tilt(agent,'incline')
    if variant in ('dwell','both'):agent.side_factory=FinishEdge
    if variant in ('relief','bridge','egress'):agent.side_factory=Relief
    if variant in ('withdraw','floor'):agent.side_factory=Withdraw
    if variant=='reserve':agent.side_factory=ReachReserve
    if variant=='pad':agent.side_factory=Withdraw
    if variant=='sense':agent.side_factory=OnlyMotion
    if variant=='combine':agent.side_factory=ConfirmMotion
    if variant=='margin':agent.side_factory=Margin
    if variant=='pivot':agent.side_factory=LoadedMargin
    if variant=='center':agent.side_factory=CenterMargin
    if variant=='balance':agent.side_factory=Balanced
    if variant=='coordinated':agent.side_factory=Coordinated
    if variant=='travel':agent.side_factory=Travel
    if variant in ('egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel'):
        from feedback_exit import install as departure
        departure(agent)
    if variant in ('pad','combine','margin','pivot','center','balance','coordinated','travel'):
        from feedback_settle import install as pad
        pad(agent,adaptive=variant in ('margin','pivot','center','balance','coordinated','travel'),pivot=variant=='pivot')
    if variant in ('floor','combine','margin','pivot','center','balance','coordinated','travel'):
        from feedback_floor_support import install as floor
        floor(agent)
    return agent

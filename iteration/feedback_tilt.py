"""Use demonstrated contact poses while preserving the measured pad pivot."""
from pathlib import Path
import numpy as np
import json
from scipy.spatial.transform import Rotation
from feedback_wipe import ContactSides

FIT=Path('out/recheck/field/pad-pose-v1.json')

def pair(axis,actual,goal,step):
    # Parallel transport preserves the loaded gripper's roll. Do not change
    # its commanded grasp or rotate about a point behind the wrist.
    diff=np.cross(axis,goal)
    d=np.linalg.norm(diff)
    gap=float(np.arctan2(d,axis@goal))
    turn=Rotation.from_rotvec(diff*(min(step,gap)/max(d,1.e-8)))
    return turn.apply(axis),gap,float(np.arccos(np.clip(actual@goal,-1.,1.))),turn

class Tilt(ContactSides):
    quantile=1
    speed=.026
    def start(self,t,p):
        super().start(t,p)
        self.goal_axis=None
        if self.phase!='align':return
        k=self.faces[-1]['face']
        if k not in ('x_neg','y_pos'):return
        fit=json.loads(FIT.read_text())
        assert fit['kind']=='train' and fit['qualified']==800
        row=np.array(fit['faces'][k]['q'])
        mid=row[1]
        # Learn approach position and shaft angle as a pair in the normal
        # frame. Access the same side of the central disk as the last exit.
        inward=row[self.quantile,3]
        transverse=np.clip(mid[4],-.12,.12)
        xy=-inward*self.normal+transverse*self.tangent
        self.goal_axis=np.r_[xy,np.sqrt(1.-xy@xy)]
        self.height=float(np.clip(mid[2],self.height-.016,self.height+.018))
        lateral=max(.152 if k=='y_pos' else .113,mid[1])
        self.center=self.origin[:2]-lateral*self.tangent
        self.entry=self.center+.155*self.normal
        # Keep a margin from the front of the table when reaching across it.
        dest=self.origin[:2]+mid[5:7]
        dest[1]=min(dest[1],self.origin[1]-.520)
        self.base_target=self.base0[:2]+np.clip(dest-self.base0[:2],[-.536,-.175],[.11,.165])
        self.path=self.base_target-self.root[:2]
        self.faces[-1].update(root_delta=self.path.tolist(),target_tip=self.entry.tolist(),
                               goal_axis=self.goal_axis.tolist(),height=self.height,turns=0)
        self.ready=False
        self.proximity=np.inf
        self.discrepancy=np.inf
        self.gap=np.inf
        self.armed_turn=False

    def align(self,t,p,local,target):
        # Translation to the new region must not be treated as completion
        # while the wrist is still turning. Limits and stop conditions stay on.
        out=super().align(t,p,local,target)
        if getattr(self,'goal_axis',None) is None or self.halt is not None:return out
        if self.phase=='approach' and not self.ready:
            self.stage=self.align_since
            self.phase='align'
            self.faces[-1].update(approach=None)
            self.good=0
        elif self.phase=='approach':
            self.faces[-1].update(actual_error=self.proximity,lag_angle=self.discrepancy)
        return out

    def prepare(self,obs,prev):
        if self.phase!='align' or getattr(self,'goal_axis',None) is None:return
        if not self.armed_turn:
            self.align_since=self.stage
            self.armed_turn=True
        self.axis=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()[:,0]
        self.commanded=Rotation.from_quat(prev[10:14]).as_matrix()

    def turn(self,a,sample):
        if (self.phase!='align' or self.halt is not None or getattr(self,'goal_axis',None) is None
                or not self.armed_turn or self.missing or not self.gate.retained()):return a
        requested=(self.frame@self.commanded)[:,0]
        self.discrepancy=float(np.arccos(np.clip(requested@self.axis,-1.,1.)))
        goal=self.goal_axis
        new,self.gap,self.proximity,Q=pair(requested,self.axis,goal,self.speed)
        self.ready=bool(self.gap<.025 and self.proximity<.26)
        if (not sample['fresh'] or not sample['aligned'] or abs(sample['angle']-self.load)>.019
                or self.discrepancy>.345 or np.linalg.norm(self.entry-self.last[:2])>.063
                or abs(self.height-self.last[2])>.027 or self.gap<.004):
            return a
        # Move the wrist and rotate it in the same query to cancel the motion
        # of the pad. Reduce rate if translation already uses most of the budget.
        change=self.frame.T@(new-requested)*.21
        d=a[7:10]-self.prior
        full=np.abs(d+change).max()
        if full>self.rate*1.5:return a
        a=a.copy()
        a[7:10]=self.prior+np.clip(d+change,-self.rate,self.rate)
        R=self.frame.T@Q.as_matrix()@self.frame@self.commanded
        a[10:14]=Rotation.from_matrix(R).as_quat()
        meta=self.faces[-1]
        meta['turns']+=1
        meta.update(angle_error=self.proximity,command_angle_error=self.gap,axis=self.axis.tolist())
        return a

class Retain(Tilt):
    """Wait for sustained pressure before retreating; keep all overload exits."""
    raise_timeout=1112
    gentle=False
    def start(self,t,p):
        super().start(t,p)
        if self.phase=='raise':
            self.climb_start=t
            self.climb=p[2]
            return
        self.hold_ticks=76 if self.faces[-1]['face']=='y_pos' else 32
        self.faces[-1]['dwell_requested']=self.hold_ticks

    def advance(self,t,p,local,target,sample):
        phase=self.phase
        out=super().advance(t,p,local,target,sample)
        if self.halt is not None or self.missing or not self.gate.retained():return out
        if self.phase=='raise' and phase=='raise':
            goal=max(self.height+.26,self.origin[2]+.225)
            if t-self.climb_start>=160:
                # The previous timeout stopped even though the measured
                # sponge was rising. Permit extra travel only with progress.
                if p[2]-self.climb<.006 and p[2]<goal-.018:
                    self.stop(t,'raised grip is no longer climbing')
                    return target
                self.climb=p[2];self.climb_start=t
            self.faces[-1]['exit_height']=float(p[2])
        if self.gentle and phase=='contact' and self.phase=='contact' and self.faces[-1]['face']=='y_pos':
            # Support a small compliance displacement through fluctuations
            # in grasp load, using the same physical constraints as Tilt.
            delta=(self.frame@(out-local))[:2]@self.normal
            if abs(sample['angle']-self.side_load)<.003 and delta<.005:
                new=out+self.frame.T@np.r_[self.normal*(.005-delta),0.]
                out=target+np.clip(new-target,-self.rate,self.rate)
        return out

class Steady(Retain):
    gentle=True
class Corridor(Retain):
    """Curve the inter-wall transit around the measured center landmark."""
    def start(self,t,p):
        super().start(t,p)
        self.excursion=np.zeros(2)
        if self.phase!='align':return
        face=self.faces[-1]['face']
        if face not in ('x_neg','y_pos'):return
        bank=json.loads((FIT.parent/'transfer-clearance-v1.json').read_text())
        assert bank['split']=='train' and bank['episodes']==800
        record=bank['faces'][face]
        assert record['demos']>=90
        pts=np.asarray(record['q'])
        # Use the empirical 70th/85th percentile of minimum clearance.
        limit=pts[3 if face=='x_neg' else 4,0]
        d=(self.align_tip+self.entry)/2-self.origin[:2]
        offset=float(d@self.tangent)
        if offset>=0:return
        space=min(.09,max(0.,limit+offset))
        self.excursion=-space*self.tangent
        self.faces[-1].update(transit_margin=float(limit),offset=float(offset),curve=self.excursion.tolist())
    def bypass(self,point,track,frac):
        # Midpoint clearance and tangent correction vanish outside the
        # traverse. Never alter the approach or force-regulated contact.
        curve=self.excursion
        return point+4*frac*(1-frac)*curve,track+4*(1-2*frac)*curve

class Edge(Corridor):
    """Support a longer stable press on the far face as well."""
    def start(self,t,p):
        super().start(t,p)
        if self.phase!='raise' and self.faces[-1]['face']=='x_neg':
            self.hold_ticks=68
            self.faces[-1]['dwell_requested']=self.hold_ticks

# Regularized logistic fit on 49 closed-loop development approaches.
# Rebuild with feedback_grip_fit.py. Inputs precede the first wall command.
FOLDED_RISK=(-2.9632573446407924,1.7031585531846085,-.2592093281307914,.7355489193137461)
APPROACH_LIMIT=-.101858745


def folded_inputs(marker,jaw,shaft):
    return np.r_[1.,np.clip([(marker-54.)/.6,(1.15-jaw)/.005,(shaft+.08)/.02],-3.,3.)]


def folded_risk(obs,sample,requested):
    q=obs['joint_pos']
    marker=sample.get('detection')
    if (marker is None or len(marker)<3 or not sample.get('aligned') or not sample.get('fresh')
            or sample['state']!='held' or not -2.93<q[54]<-2.55
            or not 1.12<sample['angle']<1.18 or not 48.<marker[0]<60.
            or not 42.<marker[1]<61. or not 400.<marker[2]<1050.
            or not -.13<requested[0,0]<-.02 or not requested[2,0]>.90
            or not np.isfinite(np.r_[marker,sample['angle'],requested.ravel()]).all()):
        return None
    z=folded_inputs(marker[0],sample['angle'],requested[0,0])
    return float(1./(1.+np.exp(-z@FOLDED_RISK)))


def limit_tilt(requested,step):
    """Reduce negative pitch only, preserving rotation about the measured tip."""
    x,z=requested[0,0],requested[2,0]
    if step>=0. or z<=.9 or x<=APPROACH_LIMIT:return 0.
    limit=np.arcsin(APPROACH_LIMIT/np.hypot(x,z))-np.arctan2(x,z)
    return float(np.clip(limit,step,0.))


class Near:
    """Align the shaft in the observed frame while keeping the loaded pad still."""
    def __init__(self,strong=False):
        f=json.loads(FIT.read_text())
        assert f['kind']=='train' and f['faces']['x_pos']['kept']>=500
        self.desired=-float(f['faces']['x_pos']['q'][0][3])
        self.bound=.21 if strong else .125
        self.hold_on_load=self.loaded_retry=False
        self.grip_alignment=False
        self.fold_risk=self.first_wall=None
        self.marked=False
        self.total=0.
        self.log=[]

    def apply(self,agent,obs,prior,a,sample):
        from hybrid_wipe import _measured,_fresh
        pressure=agent.pressure
        if (pressure is None or pressure.halt is not None or agent.failed is not None or
            pressure.phase not in ('wall','dwell','exit') or not _fresh(sample)
            or not agent.gate.retained() or abs(sample['angle']-pressure.load)>.065):return a
        if getattr(self,'keep_unloaded_pose',False) and pressure.phase in ('wall','dwell'):
            # Reorientation was measured in free space. Do not reverse it on the retry.
            return a
        if self.hold_on_load and pressure.phase in ('wall','dwell'):
            # Only the rearmed second press can reach this branch. Keep the
            # normal request and stop tilting once the pad has taken load.
            # The exit branch below still unwinds every prior adjustment.
            if (not self.loaded_retry and pressure.still>=1 and sample['tick']==agent.diag
                    and sample['state']=='held' and abs(sample['angle']-pressure.side_load)>.001):
                self.loaded_retry=True
                agent.press_retry.log.append(dict(tick=agent.diag,action='maintain_tilt',
                        bias=float(self.total),jaw=float(sample['angle']-pressure.side_load)))
            if self.loaded_retry:return a
        _,local,root,frame=_measured(obs)
        current=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()[:,0]
        requested=frame@Rotation.from_quat(prior[10:14]).as_matrix()
        if pressure.phase=='exit':
            # Unwind only after measured separation has begun.
            if pressure.wall_touch is None or pressure.age-pressure.wall_touch<12:return a
            step=min(.022,-self.total)
        else:
            # A chamber-facing finger can stop first with an upright shaft.
            # Respect the successful shallow angle once measured.
            if current[0]<-.060 or requested[0,0]<=self.desired:return a
            step=-min(.015,self.bound+self.total,max(0.,.28*(requested[0,0]-self.desired)))
            if (self.grip_alignment and pressure.phase=='wall' and self.first_wall is None
                    and pressure.wall_touch is None and pressure.wall is not None
                    and pressure.age-pressure.wall==4 and sample['tick']==agent.diag):
                self.first_wall=pressure.wall
                self.fold_risk=folded_risk(obs,sample,requested)
            if (self.grip_alignment and pressure.wall==self.first_wall
                    and self.fold_risk is not None and self.fold_risk>=.65):
                safe=limit_tilt(requested,step)
                if safe>step+1.e-7 and not self.marked:
                    self.marked=True
                    self.log.append(dict(t=agent.diag,phase=pressure.phase,bias=float(self.total),
                             sensor_x=float(current[0]),command_x=float(requested[0,0]),
                             risk=self.fold_risk,limited_step=safe,prior_step=float(step)))
                step=safe
        if abs(step)<1.e-7:return a
        stable=Rotation.from_rotvec([0.,step,0.]).as_matrix()@requested
        B=frame.T@stable
        pivot=.21*frame.T@(stable[:,0]-requested[:,0])
        next_pos=a[7:10]+pivot
        if np.linalg.norm(next_pos-local)>.089 or np.linalg.norm(next_pos-prior[7:10])>.016:return a
        self.total+=step
        a[7:10]=next_pos
        a[10:14]=Rotation.from_matrix(B).as_quat()
        self.log.append(dict(t=agent.diag,phase=pressure.phase,bias=float(self.total),
                             sensor_x=float(current[0]),command_x=float(stable[0,0])))
        return a

class Light(Tilt):
    quantile=0
class Deep(Tilt):
    quantile=2

def install(agent,variant):
    agent.side_factory={'tilt':Tilt,'light':Light,'deep':Deep,'retain':Retain,'steady':Steady,'corridor':Corridor,'edge':Edge,'incline':Edge}[variant]
    agent.near=Near(variant=='incline') if variant in ('edge','incline') else None
    old=agent._command
    def active(obs,prev,sample):
        side=agent.sides
        if side is not None:
            side.prior=prev[7:10].copy()
            side.prepare(obs,prev)
        a=old(obs,prev,sample)
        if side is None and agent.near is not None and agent.sides is None:
            return agent.near.apply(agent,obs,prev,a,sample)
        if side is None or side is not agent.sides:return a
        return side.turn(a,sample)
    agent._command=active
    return agent

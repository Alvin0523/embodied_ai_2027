"""Move through live sponge return, replacement and final lid approach.

An active rollout always enters from a measured retained sponge grip. There
is no action prefix, task identifier, hidden pose or simulator score input.
"""
import numpy as np
from hybrid_after import Memory, LiveAfter
from hybrid_install import Install

class Later:
    def __init__(self):
        self.insertion=None
        self.memory=Memory()
        self.first=None
        self.after=self.install=self.route=None
        self.events=[]

    def observe(self,obs,out,first=False):
        if first:
            self.first={key:obs[key].copy() for key in ('first_person_camera_rgb',
                     'joint_pos','gripper_pos','eef_pos','eef_quat')}
        self.memory.observe(obs,out)

    def tag(self,t,kind):
        self.events.append(dict(phase=kind,tick=t))
        print('Next phase',kind,t,flush=True)

    def predict(self,c,obs,t):
        assert c.wipe.done and c.wipe.failed is None and c.confirmed
        if self.after is None:
            if self.first is None:return c.stop(t,'no original grip memory')
            self.after=LiveAfter(self.memory,c.anchor,c.cmd,c.history,gate=c.gate)
            if getattr(self,'margin',False):self.after.clear_margin()
            self.tag(t,'sponge return')
        if self.after.failed is not None:return c.stop(t,self.after.reason)
        if not self.after.done:return self.after.predict(obs)
        if self.install is None:
            from hybrid_seated import Seated
            found=self.after.pickup
            if not found or found['held']<6 or sum(x['visual_class']=='replacement' for x in found['visual'])<2:
                return c.stop(t,'replacement grip not verified')
            check=Seated(found['old'],self.first)
            self.install=Install(found,c.cmd,c.history,verifier=check,mode=self.insertion)
            self.install.release_check.mode=getattr(self,'release_guard',None)
            self.install.soft_mount=getattr(self,'soft_mount',False)
            self.install.landing=getattr(self,'landing',False)
            self.install.expert_descent=getattr(self,'expert_descent',False)
            self.install.placement_envelope=getattr(self,'placement_envelope',False)
            self.install.opening_damping=getattr(self,'opening_damping',False)
            self.install.post_release=getattr(self,'post_release',False)
            self.tag(t,'replacement carry')
        if self.install.failed is not None:return c.stop(t,self.install.reason)
        if not self.install.done:return self.install.predict(obs)
        if self.route is None:
            if not self.install.seated or self.install.retracted<13 or self.install.route.clear<13:
                return c.stop(t,'no seated and withdrawn handoff')
            self.route=self.install.route
            self.route.compliant=self.insertion in ('flexible','reactive')
            if self.insertion in ('coupled','momentum','flexible','reactive'):
                from feedback_hinge import Coupled
                disk=self.install.verifier.center
                if disk is None:return c.stop(t,'no registered fixture for closure')
                self.route.coordinated=Coupled(self.install.old,disk,
                    {'flexible':'coupled','reactive':'momentum'}.get(self.insertion,self.insertion))
                self.route.coordinated.hand_guard=getattr(self,'hand_guard',False)
            self.route.brake_margin=getattr(self,'brake_margin',False)
            self.route.post_release=getattr(self,'post_release',False)
            self.route.cmd=c.cmd
            self.route.cut=self.route.since=t
            self.tag(t,'side approach')
        route=self.route
        if route.cause:return c.stop(t,route.cause)
        if route.finished is not None and t-route.finished>120:
            return c.stop(t,'withdrawal finished, awaiting independent assessment')
        previous=c.cmd[-1][-1]
        row=route.live(obs,t)
        if route.cause:return c.stop(t,route.cause)
        if (not np.isfinite(row).all() or (row[14:16]<=0).any() or np.max(abs(row[16:]))>1.
                or (np.any(row[16:]) and route.stage!='drive' and not (
                    route.stage=='stroke' and getattr(route,'coordinated',None) is not None
                    and route.accepted is not None and np.max(abs(row[16:]))<.52))
                or np.max(np.linalg.norm((row[:14]-previous[:14]).reshape(2,7)[:,:3],axis=1))>=.023):
            return c.stop(t,'unexpected closing motion')
        chunk=np.repeat(row[None],4,axis=0).astype(np.float32,copy=False)
        c.cmd.append(chunk.copy())
        c.history.append((float(obs['gripper_pos'][1]),float(obs['eef_pos'][1,2])))
        return chunk

    def report(self):
        a,i,r=self.after,self.install,self.route
        return dict(coupled=getattr(getattr(r,"coordinated",None),"log",[]),unload=getattr(i,"relax",[]),insertion=self.insertion,registration=getattr(getattr(i,"verifier",None),"reference",None),
                   measured_correction=getattr(getattr(i,"placement",None),"samples",[]),transitions=self.events,sponge_release=getattr(a,'release',None),
                   replacement_grasp=getattr(a,'close',None),replacement_pickup=getattr(a,'pickup',None),
                   release=getattr(i,'release',None),exit_tick=getattr(i,'exit_tick',None),
                   seated=getattr(i,'seated',False),seat_checks=getattr(getattr(i,'verifier',None),'log',[]),
                   after_events=getattr(a,'events',[]),after_log=getattr(a,'log',[]),
                   install_events=getattr(i,'events',[]),install_log=getattr(i,'log',[]),
                   brake_adjustments=getattr(r,'approach_extension',0),closure_log=getattr(r,'log',[]),press=getattr(r,'press_at',None),
                   withdrawn=getattr(r,'finished',None))

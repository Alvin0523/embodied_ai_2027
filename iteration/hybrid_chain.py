"""From-reset hybrid with measured placement, sponge retention and live wiping."""
import numpy as np
from frontier_wipe import GripGate,CAMS
from hybrid_wipe import make_anchor,remember,LiveWipe

class Chain:
    def __init__(self,policy,seed=0,retry=False,turn=None,park=False,late=False,ring=False):
        assert turn in (None,"turn","prealign","roll","roll_early","align_early","align_track","world_jaw","world_shaft","world_load","world_depth","reach","reserve","swing","brake","cruise","steer")
        self.turn=turn
        self.park=park
        self.ring=ring
        self.seat_reference=None
        self.later=None
        if late:
            from hybrid_later import Later
            self.later=Later()
        from hybrid_retry import Retry
        self.retry=Retry() if retry else None
        self.p=policy
        self.anchor=make_anchor(seed)
        self.cmd=[]
        self.history=[]
        self.early_anchor=None
        self.confirmed=False
        self.gate=None
        self.wipe=None
        self.prev=None
        self.block=None
        self.start=None
    def stop(self,t,why):
        if self.block is None:
            self.block=dict(tick=t,reason=why)
            print('Stop',self.block,flush=True)
        action=np.repeat(self.cmd[-1][-1:],4,axis=0)
        action[:,16:]=0.
        self.cmd.append(action)
        return action
    def predict(self,obs):
        t=len(self.cmd)*4
        p=self.p
        f=p.finish
        if self.block is not None:return self.stop(t,'paused')
        if self.later is not None and self.wipe is not None and self.wipe.done and self.wipe.failed is None:
            return self.later.predict(self,obs,t)
        if self.gate is not None and (self.retry is None or self.retry.opening is None):
            self.gate.observe(t,obs)
        if self.retry is not None:
            command=self.retry.intervene(self,obs,t)
            if command is not None:
                if self.later is not None:self.later.observe(obs,command)
                return command
        if self.gate is not None:
            sample=self.gate.samples[-1]
            if sample['state']=='lost':return self.stop(t,'lost measured load')
            if self.wipe is None and t-f.close_tick>=124:
                if not (self.confirmed and f.allow_tick is not None and
                        p.release_tick<f.allow_tick<=f.close_tick and not f.seat.lost and
                        self.anchor.grips==2 and self.anchor.first is not None):
                    return self.stop(t,'missing prerequisite')
                if self.gate.retained():
                    self.start=t
                    factory=LiveWipe
                    opts={}
                    if self.turn in ('cruise','steer'):
                        from feedback_cruise import LiveWipe as factory
                        opts['scheme']=self.turn
                    elif self.turn in ('swing','brake'):
                        from feedback_carry_guard import LiveWipe as factory
                        opts['scheme']=self.turn
                    elif self.turn in ('reach','reserve'):
                        from feedback_reach import LiveWipe as factory
                        opts['extent']=self.turn
                    elif self.turn in ('world_jaw','world_shaft','world_load','world_depth'):
                        from feedback_pad_frame import LiveWipe as factory
                        opts['worldmode']=self.turn.split('_')[1]
                    elif self.turn in ('align_early','align_track'):
                        from feedback_roll import LiveWipe as factory
                        opts['tracking']=self.turn=='align_track'
                    elif self.turn in ('roll','roll_early'):
                        from hybrid_wipe_v3 import LiveWipe as factory
                        opts['prealign']=self.turn=='roll_early'
                    elif self.turn:
                        from hybrid_wipe_v2 import LiveWipe as factory
                        opts['prealign']=self.turn=='prealign'
                    planner=getattr(f.sponge,'planner',None)
                    if planner is not None:planner.carry(self.anchor,f.sponge,t)
                    self.wipe=factory(p.m,self.anchor,f.close_tick,self.cmd,self.history,gate=self.gate,**opts)
                    if getattr(self,'wallctl',None):
                        from feedback_wipe import install as install_feedback
                        install_feedback(self.wipe,self.wallctl,shift_approach=getattr(self,'shift_approach',False))
                        if getattr(self,'grip_alignment',False):
                            self.wipe.near.grip_alignment=True
                            self.wipe.flat_pad.grip_alignment=True
                        if getattr(self,'withdraw_progress',False):
                            from feedback_exit import Progress
                            dep=self.wipe.departure
                            dep.progress=Progress(dep.log)
                        if getattr(self,'surface_checks',False):
                            self.wipe.press_retry.pitch_enabled=True
                            self.wipe.press_retry.shear_check=getattr(self,'shear_check',False)
                            self.wipe.press_retry.wall_pivot=getattr(self,'wall_pivot',False)
                            self.wipe.press_retry.finger_clearance=getattr(self,'finger_clearance',False)
                            self.wipe.press_retry.free_roll=getattr(self,'free_roll',False)
                            self.wipe.press_retry.review_slide=getattr(self,'review_slide',False)
                            self.wipe.floor_response.delayed=True
                        if getattr(self,'wrist_response',False):
                            from feedback_wrist_response import bind as sense_load
                            sense_load(self.wipe,final_support=getattr(self,'final_support',False))
                            self.wipe.side_factory.settle_retry=getattr(self,'settle_retry',False)
                            self.wipe.side_factory.verify_unload=getattr(self,'verify_unload',False)
                            self.wipe.side_factory.retry_after_pressure=getattr(self,'retry_after_pressure',False)
                            self.wipe.side_factory.supported_clearance=getattr(self,'supported_clearance',False)
                            self.wipe.side_factory.settle_entry=getattr(self,'settle_entry',False)
                            self.wipe.side_factory.glide=getattr(self,'glide',False)
                            self.wipe.side_factory.touch_feedback=getattr(self,'touch_feedback',False)
                            self.wipe.side_factory.calibrated_retry=getattr(self,'calibrated_retry',False)
                        if getattr(self,'early_descent',False) or getattr(self,'wrist_response',False):
                            from feedback_downstroke import bind as descend
                            descend(self.wipe,retry_only=not getattr(self,'early_descent',False))
                    if self.park in ('stance','advance'):
                        from feedback_workspace import install
                        install(self.wipe,self.park)
                    elif self.park:
                        from hybrid_floor_park import install
                        install(self.wipe)
                    if getattr(self,'reach_forecast',False):
                        from feedback_reach_hook import install as look
                        look(self.wipe).model.positive_entry=getattr(self,'positive_entry',False)
                    if getattr(self,'transport_forecast',False):
                        from feedback_transport_hook import install as carry_look
                        carry_look(self.wipe).allow_inward=getattr(self,'inward_reach',False)
                    print('Live floor handoff',t,'from',f.close_tick,flush=True)
                elif t-f.close_tick>=156:
                    return self.stop(t,'no sustained raised grip')
        if self.wipe is not None:
            if self.wipe.failed is not None:return self.stop(t, self.wipe.reason)
            if self.wipe.done:return self.stop(t,'wipe completed, awaiting downstream handoff')
            a=self.wipe.predict(obs)
            assert len(self.cmd)*4==t+4 and (a[:,15]<0).all()
            return a
        out=p.predict(obs)[:4].copy()
        assert out.shape==(4,20) and np.isfinite(out).all()
        self.history.append((float(obs['gripper_pos'][1]),float(obs['eef_pos'][1,2])))
        edge=bool(out[0,15]<0 and (not self.cmd or self.cmd[-1][-1,15]>=0))
        if edge and p.carry_tick is None:
            # The observed pose at the most recent old-part close is provisional.
            # Discard any failed attempt. Bind only after measured lift.
            self.anchor.first=None
            self.anchor.last=False
            self.anchor.grips=0
            self.early_anchor=t
            remember(self.anchor,obs)
            self.anchor.observe(obs,out)
            if self.ring:
                from hybrid_seated import Seated
                check=Seated(self.anchor.interior,obs)
                self.seat_reference=check.reference
                if check.center is not None:
                    delta=check.center[:2]-self.anchor.interior[:2]
                    if np.linalg.norm(delta)<.098:
                        # Move the estimated chamber center to the visually
                        # measured disk. Keep the learned contact height.
                        self.anchor.interior[:2]+=delta
                        self.anchor.first[:2]+=delta
        if p.carry_tick==t:
            self.confirmed=bool(p.grasp_tick==self.early_anchor and self.anchor.first is not None)
        if p.release_tick==t:
            assert out[0,15]>0
            self.anchor.observe(obs,out)
        if f.close_tick==t:
            assert edge and f.allow_tick is not None and p.release_tick<f.allow_tick<=t
            if not self.confirmed or f.seat.lost:return self.stop(t,'unverified carry or lost tray')
            self.anchor.observe(obs,out)
            planner=getattr(f.sponge,'planner',None)
            if getattr(planner,'reposition',False) and getattr(planner,'settled',False):
                self.anchor.closure_orientation=np.asarray(obs['eef_quat'][1]).copy()
                self.anchor.closure_pitch=float(planner.pitch)
            if getattr(self,'wallctl',None) in ('support','both','bridge','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive'):
                from feedback_retained import ObservedGrip
                self.gate=ObservedGrip(t)
            else:
                self.gate=GripGate(t)
            self.gate.previous=self.prev
            self.gate.observe(t,obs)
        if p.release_tick is not None and f.close_tick is None:self.prev=obs[CAMS[2]].copy()
        if self.later is not None:self.later.observe(obs,out,first=(edge and p.carry_tick is None))
        self.cmd.append(out)
        return out

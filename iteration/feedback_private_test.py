"""CPU-only resource audit. No action predictions, no simulated score or deployed code."""
from pathlib import Path
import sys,json,os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
root=Path(os.environ['CANDIDATE_ROOT']).resolve(strict=True)
os.chdir(root);sys.path[:]=[str(root),str(root/'iteration')]+[s for s in sys.path if s and Path(s).is_relative_to(root.parent)]
print('bundled runtime',sys.version,flush=True)
sys.path=[p for p in sys.path if 'ecm2027_sim_track'not in p]
print('cwd',os.getcwd(),flush=True)
os.environ.update(HF_HUB_CACHE=str(root/'.cache/hub'),HF_HUB_OFFLINE='1',ECM_CHECKPOINT='pilot/batch-1798098725/checkpoints/001000/pretrained_model')
import torch,numpy as np
from unittest.mock import patch
from types import SimpleNamespace
BASE=Path.cwd()
seen=set()
def accessed(event,args):
    if event!='open':return
    p=args[0]
    if not isinstance(p,str):return
    s=p.removeprefix(str(BASE)+'/')
    if s.startswith(('out/','pilot/','iteration/')) and not s.endswith(('.py','.pyc')):
        seen.add(s)
sys.addaudithook(accessed)
try:
    from galbot_client.hybrid_backend import Factory,Profile
    from galbot_client.client import Session
    import grpc,cv2,numpy,lerobot,transformers
    from joint_eval import Joint
    shared=SimpleNamespace()
    def feature_placeholder(self,i,step,**kw):
        self.mode='head'
        self.seed=0
        self.trace=[]
        self.m=shared
    toCPU=lambda v,*a,**k:v
    def redirected(fn):
        def copy(obj,*args,**kw):
            def device(s):return 'cpu' if isinstance(s,(torch.device,str)) and str(s).startswith('cuda') else s
            kw={k:device(v)if k=='device' else v for k,v in kw.items()}
            return fn(obj,*map(device,args),**kw)
        return copy
    with patch.object(torch.Tensor,'to',redirected(torch.Tensor.to)),patch.object(torch.nn.Module,'to',redirected(torch.nn.Module.to)),patch.object(Joint,'__init__',feature_placeholder),patch.object(torch.nn.Module,'cuda',toCPU),patch.object(torch.Tensor,'cuda',toCPU):
        selected=Profile(**json.loads(Path("hybrid-profile.json").read_text()))
        pool=Factory(selected)
        a,b=pool(),pool()
        assert a.wallctl==b.wallctl==selected.wall
        assert a.turn==b.turn==selected.turn and a.park==b.park==selected.park
        if hasattr(selected,'release_guard'):
            for state in (a,b):
                assert state.later.brake_margin==selected.brake_margin
                if hasattr(selected,'touch_feedback'):
                    assert state.touch_feedback==selected.touch_feedback
                if hasattr(selected,'wall_pivot'):
                    assert state.wall_pivot==selected.wall_pivot
                if hasattr(selected,'final_support'):
                    assert state.final_support==selected.final_support
                if hasattr(selected,'shear_check'):
                    assert state.shear_check==selected.shear_check
                if hasattr(selected,'focus_lid'):
                    assert (state.p.guard.focus is not None)==selected.focus_lid
                if hasattr(selected,'opening_damping'):
                    assert state.later.opening_damping==selected.opening_damping
                if hasattr(selected,'placement_envelope'):
                    assert state.later.placement_envelope==selected.placement_envelope
                if hasattr(selected,'expert_descent'):
                    assert state.later.expert_descent==selected.expert_descent
                if hasattr(selected,'landing'):
                    assert state.later.landing==selected.landing
                if hasattr(selected,'preshape'):
                    assert state.p.finish.preshape==selected.preshape
                if hasattr(selected,'glide'):
                    assert state.glide==selected.glide
                if hasattr(selected,'grip_alignment'):
                    assert state.grip_alignment==selected.grip_alignment
                if hasattr(selected,'shift_approach'):
                    assert state.shift_approach==selected.shift_approach
                if hasattr(selected,'soft_mount'):
                    assert state.later.soft_mount==selected.soft_mount
                if hasattr(selected,'post_release'):
                    assert state.later.post_release==selected.post_release
                assert state.later.release_guard==selected.release_guard
                if hasattr(selected,'settle_retry'):
                    assert state.settle_retry==selected.settle_retry
                if hasattr(selected,'review_slide'):
                    assert state.review_slide==selected.review_slide
                if hasattr(selected,'free_roll'):
                    assert state.free_roll==selected.free_roll
                if hasattr(selected,'calibrated_retry'):
                    assert state.calibrated_retry==selected.calibrated_retry
                if hasattr(selected,'supported_clearance'):
                    assert state.supported_clearance==selected.supported_clearance
                if hasattr(selected,'settle_entry'):
                    assert state.settle_entry==selected.settle_entry
                if hasattr(selected,'retry_after_pressure'):
                    assert state.retry_after_pressure==selected.retry_after_pressure
                if hasattr(selected,'finger_clearance'):
                    assert state.finger_clearance==selected.finger_clearance
                if hasattr(selected,'verify_unload'):
                    assert state.verify_unload==selected.verify_unload
                    if selected.verify_unload:
                        from feedback_wrist_response import unloading
                        assert unloading([],0,48,.008) is None
                if hasattr(selected,'inward_reach'):
                    assert state.inward_reach==selected.inward_reach
                    assert state.withdraw_progress==selected.withdraw_progress
                    if selected.seat_rebound:
                        from feedback_seat_live import Rebound
                        assert callable(Rebound.vote)
                assert state.transport_forecast==selected.transport_forecast
                assert state.reach_forecast==selected.reach_forecast
            if selected.release_guard=='intent':
                from feedback_release_intent import score,confirm
                assert score([],[],np.zeros(3),.092) is None
                assert callable(confirm)
            if selected.reach_forecast or selected.transport_forecast:
                from feedback_reach_lookahead import Lookahead
                Lookahead.from_project('.')
            if selected.transport_forecast:
                from feedback_transport_hook import TransportHook
                assert callable(TransportHook.command)
        if selected.wall in ('coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry'):
            from feedback_retained import ObservedGrip
            from feedback_wipe import install
            fresh=SimpleNamespace(_command=lambda *a:None)
            u=install(fresh,selected.wall)
            retained=ObservedGrip(0)
            assert retained.fit and u is fresh
            assert all(hasattr(u,k) for k in ('departure','flat_pad','floor_response'))
            assert hasattr(u,'press_retry')==(selected.wall in ('repress','supported','verified','motion','soft_load','travel_retry'))
            if selected.wall in ('supported','verified','motion','soft_load'):
                assert getattr(u.side_factory,'link_check',False)==(selected.wall in ('verified','motion','soft_load'))
                assert getattr(u.side_factory,'motion_check',False)==(selected.wall in ('motion','soft_load'))
                assert getattr(u.floor_response,'check_impulse',False)==(selected.wall=='soft_load')
                assert getattr(u.side_factory,'soft_contact',False)==(selected.wall=='soft_load')
                assert u.press_retry.protect_retry and u.side_factory.far_only
                assert u.side_factory.load_only and not u.near.hold_on_load
            if getattr(selected,'wrist_response',False):
                from feedback_wrist_response import bind as sense
                from feedback_downstroke import bind as stroke
                u.sides=None
                sense(u)
                stroke(u,retry_only=not selected.early_descent)
                if selected.wall in ('motion','soft_load'):
                    from feedback_fingers import FingerCheck
                    from feedback_wrist_response import WristCheck
                    assert issubclass(u.side_factory,FingerCheck)
                    assert u.side_factory.needs_retest is WristCheck.needs_retest
                assert u.shaft_bound and u.down_bound and 0.<u.side_factory.stroke_prior<=.004
                assert u.side_factory.after_reentry==bool(not selected.early_descent)
                assert a.wrist_response and b.wrist_response
                print('Wrist and downstroke',u.side_factory.stroke_prior)
            print('Loaded grip cross-check and adaptive contact support for',selected.wall)
        if getattr(selected,'verify_trend',False):assert a.p.finish.seat.watch and b.p.finish.seat.watch
        if getattr(selected,'approach_planner',None):assert a.p.finish.approach_planner==selected.approach_planner
        assert a is not b and a.p is not b.p and a.p.m is b.p.m
        assert a.p.finish is not b.p.finish and a.p.finish.seat is not b.p.finish.seat
        assert a.p.finish.sponge is not b.p.finish.sponge
        assert a.p.wrist is not b.p.wrist and a.p.spatial is not b.p.spatial and a.later is not b.later
        assert a.p.ensemble[0][0] is b.p.ensemble[0][0]
        # Explicitly cover the lazy post-lift ensemble and closure head.
        # The fake backbone only covers construction, these are real weights.
        from hybrid_wipe import _Transport
        from night_close_policy import SideView
        late=_Transport(None)
        assert len(late.heads)==2
        for k,(net,z) in enumerate(late.heads):
            assert z['info']['model']==k and z['info']['mode']==0
            y=net(torch.zeros((1,425)))
            assert y.shape==(1,4,21) and torch.isfinite(y).all()
        view=SideView()
        assert np.isfinite(view.threshold)
        print('Two wipe heads evaluated, closure head loaded')
        tracked=[(n,getattr(m,'__file__',None))for n,m in sys.modules.items()]
        external=[(n,k)for n,k in tracked if k and k.startswith('/') and not Path(k).is_relative_to(root.parent)]
        if external:raise RuntimeError("non-bundle import "+str(external[:3]))
        print('imports',len(tracked),'external',len(external))
        print('CPU wrapper cloning passed, GR00T omitted',len(pool.memo))
finally:
    paths=sorted(seen)
    print('resources',len(paths))
    print('final audit',paths[-3:])

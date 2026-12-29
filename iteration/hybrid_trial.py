"""Direct simulation from each matched start without expert prefixes."""
import json,os
from approach_confirm import build_policy
from hybrid_benchmark import run
from heading_trace import Record
from frontier_chain import Chain,np
from confirm_watch import atomic,read
from hybrid_launch import alive,verify
from intent_goal_live import Correction
from intent_recenter import Recenter
from pathlib import Path
ROOT=Path("out/recheck/hybrid")/os.environ["ECM_EXPERIMENT"]
def trial(i):
    assert __debug__ and alive() and not any((p/'STOP').exists() for p in [ROOT,ROOT.parent])
    verify(ROOT,os.environ['HYBRID_LOCK'])
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    if spec.get('interface')=='participant':
        from feedback_client_trial import exercise
        agent,result,commands=exercise(spec,folder,run)
        policy=agent.p
        step=read(Path(spec['reference']['fit'])/'ready.json')['step']
        mode='participant'
        head=drop=frame=motion_map=lid=gain=grip=opener=rail=field=dock=None
        extra_seat=policy.finish.seat if hasattr(policy.finish.seat,'audit') else None
    else:
        if 'rng' in spec:
            from night_chain import seed_all
            seed_all(spec['rng'],live=True)
        policy,step=build_policy('guardedC68',0,[dict(spec['reference'])])
        mode=spec['mode']
        head=None
        if mode!='reference':
            head=Correction(mode)
            policy.spatial.corrector=head
        if spec['adjust']:policy.wrist=Recenter(policy.wrist)
        if spec.get('center'):
            from hybrid_center import install as install_center
            install_center(policy)
        drop=None
        if spec.get('drop'):
            from hybrid_drop import install as install_drop
            drop=install_drop(policy,spec['drop'])
        frame=None
        if spec.get('memory'):
            from feedback_memory import install as install_memory
            frame=install_memory(policy,spec['memory'])
        motion_map=None
        if spec.get('map_tray'):
            from feedback_occlusion import install as install_map
            motion_map=install_map(policy,spec['primary_map'])
        if spec.get('object_frame'):
            from feedback_part import install as install_frame
            frame=install_frame(policy,spec['object_frame'])
        lid=None
        if spec.get('lid'):
            from hybrid_lid import install as install_lid
            lid=install_lid(policy)
        gain=grip=None
        if spec.get('feedback'):
            from feedback_live import Reacquire,WristFeedback
            if spec.get('recover'):gain=policy.guard=Reacquire(lid)
            grip=policy.wrist=WristFeedback(policy.wrist,spec.get('reach',False))
        opener=None
        if spec.get("under"):
            from hybrid_open import Refine
            opener=policy.spatial=Refine(policy.spatial,spec.get('method','soft'))
        rail=None
        if spec.get('rail'):
            from feedback_base import Rail
            rail=policy.spatial=Rail(policy.spatial,spec['rail'])
        field=None
        if spec.get('field') is not None:
            from feedback_field import Field
            field=policy.spatial=Field(policy.spatial,spec['field'],spec['support'],spec['blend'])
        if spec.get('angle'):
            from night_chain_angle_policy import AngleSeat
            from phase_advance import FinalDescent
            policy.finish.seat=AngleSeat()
            policy.finish.sponge=FinalDescent()
        if spec.get('sponge'):
            if spec['sponge']=='confirm':
                from hybrid_confirm import install
            elif spec['sponge']=='registered':
                from hybrid_sponge_seat import install
            else:
                from hybrid_sponge import install
            install(policy,spec['sponge'])
            if spec.get('lift_mode'):policy.finish.lift_mode=spec['lift_mode']
            if spec.get('approach_planner'):policy.finish.approach_planner=spec['approach_planner']
        extra_seat=None
        if spec.get('seating'):
            from feedback_seat_live import install as install_multiview
            extra_seat=install_multiview(policy,spec.get('corroborate',False))
            extra_seat.watch=spec.get('verify_trend',False)
            extra_seat.renewal=spec.get('verify_again',False)
            extra_seat.check_late=spec.get('late_verification',False)
        if spec.get('wipe'):
            from hybrid_chain import Chain as ActiveChain
            agent=ActiveChain(policy,retry=spec.get('retry',False),turn=spec.get('turn'),park=spec.get('park',False),late=spec.get('late',False),ring=spec.get('ring',False))
        else:agent=Chain(policy)
        if spec.get('insertion'):
            agent.later.insertion=spec['insertion']
            agent.later.margin=spec.get('return_margin',False)
            agent.later.hand_guard=spec.get('hand_guard',False)
            agent.later.release_guard=spec.get('release_guard')
            agent.later.brake_margin=spec.get('brake_margin',False)
        if spec.get('reach_forecast'):agent.reach_forecast=True
        if spec.get('positive_entry'):agent.positive_entry=True
        if spec.get('transport_forecast'):agent.transport_forecast=True
        if spec.get('wallctl'):
            agent.wallctl=spec['wallctl']
        if 'rng' in spec:seed_all(spec['rng'],live=True)
        dock=None
        if spec.get('dock'):
            from hybrid_dock import Dock
            dock=Dock(agent,spec['dock'])
        wrapped=Record(dock or agent)
        # A bounded preview may end once a failure is conclusive for this window.
        # No success flags are available to the policy or to this early exit.
        def preview_reason(n):
            if dock:
                if dock.reason:return dock.reason
                n-=dock.ticks
            if spec['steps']>=45000:return
            if agent.block is not None and n>=agent.block['tick']+48:return 'blocked'
            if n>=1700 and not policy.authorized:
                # Give a nearly corroborated transition a few seconds to settle.
                # The extra observations do not themselves confer permission.
                tail=getattr(lid,'samples',[])[-16:]
                if n>=2000 or len(tail)<16 or not all(min(s[:2])>.985 and s[2]>.54 and not s[6] for s in tail):
                    return 'lid not visually confirmed'
            if n>=2700 and policy.carry_tick is None:return 'no measured carry in 54 s'
            if policy.release_tick is None and policy.carry_tick is not None:
                if getattr(getattr(policy,'drop_gate',None),'dropped',False):return 'lost during carry'
                if n-policy.carry_tick>=2500:return 'no release within 50 s of measured carry'
            f=policy.finish
            if policy.release_tick is not None and n-policy.release_tick>=1140 and f.close_tick is None:
                return 'no sponge grasp command within 22.8 s of release'
        wrapped.preview_reason=preview_reason
        result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
        wrapped.save(folder/'robot.npz',4)
        commands=np.concatenate((dock.commands if dock else [])+agent.cmd)[:result['steps']]
    history=head.history if head is not None else []
    atomic(folder/"recenter.json",json.dumps(getattr(policy.wrist,'events',[]),indent=2))
    atomic(folder/'decisions.json',json.dumps(history))
    path=next(folder.glob('run/episodes/*/env_0000/episode_000000/events.jsonl'))
    hits={}
    delay=dock.ticks if dock else 0
    def clock(t):return None if t is None else t+delay
    idx=0
    for line in path.open():
        e=json.loads(line)
        if e['type']=='score_point':hits[e['point']]=e['sim_time_s']
        if e['type']=='action':
            assert np.allclose(commands[idx],e['values'],atol=1e-5,rtol=1e-5)
            idx+=1
    assert idx==result['steps'] and (idx==spec['steps'] or result['complete'] or result.get('early_stop'))
    guard=[(clock(t),a,b) for t,a,b in policy.guard_log]
    np.savez(folder/'trace.npz',cmd=commands,guard=np.asarray(guard))
    closed=commands[:,15]<0
    first=int(np.argmax(closed)) if closed.any() else None
    permission=next((t for t,_,v in guard if v),None)
    stable=hits.get('1b_lid_stable_open')
    unsafe=any(t is not None and (stable is None or t/50<stable) for t in [permission,first])
    lifted=hits.get('2_part_lifted_1cm')
    valid=bool(None not in (stable,permission,first,lifted) and stable<=permission/50<=first/50<lifted)
    packed=hits.get('3_part_in_box_stable')
    release=clock(policy.release_tick)
    verified_pack=bool(valid and release is not None and policy.carry_tick is not None
        and first<clock(policy.carry_tick)<release and lifted<release/50 and packed is not None
        and release/50<=packed and commands[release,15]>0 and agent.confirmed)
    f=policy.finish
    unsupported=f.allow_tick is not None and (not verified_pack or packed>clock(f.allow_tick)/50)
    sponge=hits.get('4a_sponge_picked_up')
    verified_sponge=bool(verified_pack and not unsupported and f.allow_tick is not None
        and f.close_tick is not None and sponge is not None and agent.start is not None
        and f.allow_tick<=f.close_tick and clock(f.close_tick)/50<sponge<clock(agent.start)/50)
    retained=bool(verified_sponge and agent.wipe and agent.wipe.failed is None
        and not agent.block and agent.gate and agent.gate.retained()
        and '4b_wipe_floor' in hits and hits['4b_wipe_floor']>clock(agent.start)/50)
    def dump(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if hasattr(x,'item') and x.numel()==1:return x.item()
        return str(x)
    retry=getattr(agent,'retry',None)
    extra=dict(seat_reference=getattr(agent,'seat_reference',None),park_events=getattr(getattr(agent.wipe,"parker",None),"events",[]),
               park_log=getattr(getattr(agent.wipe,"parker",None),"log",[]),drop=getattr(drop,'events',[]),shaft=getattr(agent.wipe,'shaft_log',[]),lid_events=getattr(lid,'events',[]),
               focus_events=getattr(getattr(policy,'guard',None),'focus_events',[]),lid_samples=getattr(lid,'samples',[]),under=getattr(opener,'log',[]),turns=getattr(agent.wipe,'turn_log',[]),recovery=getattr(retry,'log',[]),prior_attempts=getattr(retry,'attempts',[]),
               tracking=getattr(getattr(f,'_hybrid_track',None),'events',[]),
               corrections=getattr(f.sponge,'audit',[]),confirmed=agent.confirmed,block=agent.block,permission=f.allow_tick,close=f.close_tick,
               start=agent.start,finish=f.log,seat=getattr(f.seat,'log',[]),
               sponge=getattr(f.sponge,'events',[]),seat_events=getattr(f.seat,'events',[]),sponge_history=getattr(f.sponge,'history',[]),sponge_log=getattr(f.sponge,'log',[]),gate=getattr(agent.gate,'samples',[]),
               egress=getattr(getattr(agent.wipe,'departure',None),'log',[]),
               near=getattr(getattr(agent.wipe,"near",None),"log",[]),wipe=getattr(agent.wipe,'log',[]),wiped=getattr(agent.wipe,'events',[]))
    later=getattr(agent,'later',None)
    if dock:
        extra['dock']=dict(mode=dock.mode,samples=dock.samples,complete=dock.done,reason=dock.reason,
                           policy_tick_origin=delay)
    if spec.get('feedback'):
        extra.update(lid_recovery=getattr(gain,'report',[]),grasp_evidence=getattr(grip,"report",[]))
    if spec.get('lift_mode'):
        extra['lift_fit']=getattr(getattr(f.sponge,'raise_model',None),'log',[])
    if extra_seat is not None:extra['seat_multiview']=extra_seat.audit
    if getattr(agent,'wallctl',None):extra['sides']=getattr(getattr(agent.wipe,'sides',None),'faces',[])
    if motion_map is not None:extra['map_audit']=motion_map.sensor.audit
    if frame is not None:extra['part_tracking']=frame.log
    if spec.get('feedback'):
        extra['release_audit']=getattr(policy.drop_gate,'log',[])
        extra['tray_tracking']=getattr(policy.rim,'log',[])
    if field is not None:extra['field']=field.log
    if rail is not None:extra['rail']=rail.log
    if hasattr(agent.wipe,'transport_hook'):extra['transport_forecast']=agent.wipe.transport_hook.events
    if hasattr(agent.wipe,'reach_hook'):extra['reach_forecast']=agent.wipe.reach_hook.events
    if hasattr(agent.wipe,'press_retry'):extra['press_retry']=agent.wipe.press_retry.log
    if hasattr(agent.wipe,'flat_pad'):extra['settle_roll']=agent.wipe.flat_pad.log
    if hasattr(agent.wipe,'floor_response'):extra['floor_response']=agent.wipe.floor_response.log
    if hasattr(agent.wipe,'surface'):extra['surface_check']=agent.wipe.surface.log
    if hasattr(agent.wipe,'transfer_trace'):extra['reach_check']=agent.wipe.transfer_trace
    if hasattr(agent.wipe,'frame_log'):extra['frame_log']=agent.wipe.frame_log
    if hasattr(agent.wipe,'roll_adjustments'):extra['roll_adjustments']=agent.wipe.roll_adjustments
    if later is not None:extra['later']=later.report()
    atomic(folder/'handoff.json',json.dumps(extra,default=dump))
    row=dict(family='hybrid',sponge_permit=clock(f.allow_tick),sponge_close=clock(f.close_tick),wipe_start=clock(agent.start),
        dock_ticks=delay,dock_ready=dock.done if dock else None,
        blocked=dict(agent.block,tick=clock(agent.block['tick'])) if agent.block else None,verified_pack=verified_pack,verified_sponge=verified_sponge,
        unsupported=unsupported,retained_candidate=retained,adjust=spec['adjust'],adjustments=len(getattr(policy.wrist,'events',[])),scene=spec['scene'],mode=mode,assisted=False,development=True,
        checkpoint_step=step,transfer=clock(policy.transfer),permission=permission,first_close=first,
        premature=unsafe,stable=stable,verified_lift=valid,carry=clock(policy.carry_tick),release=release,policy_release_tick=policy.release_tick,
        corrections=len(history),holds=sum(q['hold'] for q in history),events=hits,**result)
    if 'learn_draw' in spec:
        row.update(training_only=True,learning_pair=spec['learn_pair'],
                   learning_draw=spec['learn_draw'],family='contact_training')
    if 'probe_weights'in spec:
        assert 'learn_draw'not in spec
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='contact_validation')
    if spec.get('development_group')=='relief_pilot':
        assert spec['release_guard']==('unwind_only' if spec['probe_arm'] else 'both')
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='relief_pilot')
    if spec.get('development_group')=='fixture_pilot':
        assert spec['release_guard']==('probe' if spec['probe_arm'] else 'both')
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='fixture_pilot')
    if 'wrist_response'in spec and spec.get('development_group')=='shaft_pilot':
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers','early_descent')).intersection(spec)
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='shaft_pilot')
    if 'surface_checks'in spec and 'probe_pair'in spec:
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers')).intersection(spec)
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='recovery_pilot')
    if 'check_fingers'in spec:
        assert not set(('learn_draw','probe_weights','demo_descent')).intersection(spec)
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='finger_pilot')
    if 'demo_descent'in spec:
        assert 'learn_draw'not in spec and 'probe_weights'not in spec
        row.update(training_only=False,probe_pair=spec['probe_pair'],probe_arm=spec['probe_arm'],
                   family='vertical_pilot')
    atomic(folder/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':
    task=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if 'GALBOT_LEARN_ROW' in os.environ:
        from feedback_pair_worker import cases
        slot=int(os.environ['GALBOT_LEARN_ROW'])
        assert slot in cases(read(ROOT/'plan.json'),task)
        trial(slot)
    else:trial(task)

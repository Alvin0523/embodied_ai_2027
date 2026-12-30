"""Direct simulation from each matched start without expert prefixes."""
import json,os
from approach_confirm import build_policy,run
from heading_trace import Record
from frontier_chain import Chain,np
from confirm_watch import atomic,read
from evening_budget import alive
from intent_goal_live import Correction
from intent_recenter import Recenter
from pathlib import Path
ROOT=Path("out/recheck/evening")/os.environ["ECM_EXPERIMENT"]
def trial(i):
    assert __debug__ and alive() and not any((p/'STOP').exists() for p in [ROOT,ROOT.parent])
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    policy,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    mode=spec['mode']
    head=None
    if mode!='reference':
        head=Correction(mode)
        policy.spatial.corrector=head
    if spec['adjust']:policy.wrist=Recenter(policy.wrist)
    agent=Chain(policy)
    wrapped=Record(agent)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    wrapped.save(folder/'robot.npz',4)
    history=head.history if head is not None else []
    atomic(folder/"recenter.json",json.dumps(getattr(policy.wrist,'events',[]),indent=2))
    atomic(folder/'decisions.json',json.dumps(history))
    path=next(folder.rglob('events.jsonl'))
    hits={}
    commands=np.concatenate(agent.cmd)[:result['steps']]
    idx=0
    for line in path.open():
        e=json.loads(line)
        if e['type']=='score_point':hits[e['point']]=e['sim_time_s']
        if e['type']=='action':
            assert np.allclose(commands[idx],e['values'],atol=1e-5,rtol=1e-5)
            idx+=1
    assert idx==result['steps'] and (idx==spec['steps'] or result['complete'])
    np.savez(folder/'trace.npz',cmd=commands,guard=np.asarray(policy.guard_log))
    closed=commands[:,15]<0
    first=int(np.argmax(closed)) if closed.any() else None
    permission=next((t for t,_,v in policy.guard_log if v),None)
    stable=hits.get('1b_lid_stable_open')
    unsafe=any(t is not None and (stable is None or t/50<stable) for t in [permission,first])
    lifted=hits.get('2_part_lifted_1cm')
    valid=bool(None not in (stable,permission,first,lifted) and stable<=permission/50<=first/50<lifted)
    packed=hits.get('3_part_in_box_stable')
    release=policy.release_tick
    verified_pack=bool(valid and release is not None and policy.carry_tick is not None
        and first<policy.carry_tick<release and lifted<release/50 and packed is not None
        and release/50<=packed and commands[release,15]>0 and agent.confirmed)
    f=policy.finish
    unsupported=f.allow_tick is not None and (not verified_pack or packed>f.allow_tick/50)
    sponge=hits.get('4a_sponge_picked_up')
    verified_sponge=bool(verified_pack and not unsupported and f.allow_tick is not None
        and f.close_tick is not None and sponge is not None and agent.start is not None
        and f.allow_tick<=f.close_tick and f.close_tick/50<sponge<agent.start/50)
    retained=bool(verified_sponge and agent.wipe and agent.wipe.failed is None
        and not agent.block and agent.gate and agent.gate.retained()
        and '4b_wipe_floor' in hits and hits['4b_wipe_floor']>agent.start/50)
    row=dict(verified_pack=verified_pack,verified_sponge=verified_sponge,
        unsupported=unsupported,retained_candidate=retained,adjust=spec['adjust'],adjustments=len(getattr(policy.wrist,'events',[])),scene=spec['scene'],mode=mode,assisted=False,development=True,
        checkpoint_step=step,transfer=policy.transfer,permission=permission,first_close=first,
        premature=unsafe,stable=stable,verified_lift=valid,carry=policy.carry_tick,release=policy.release_tick,
        corrections=len(history),holds=sum(q['hold'] for q in history),events=hits,**result)
    atomic(folder/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']))

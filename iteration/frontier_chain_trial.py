"""Selected development starts, fully live from reset. No promotion or held-out claim."""
from pathlib import Path
import json,os
from approach_confirm import build_policy,run
from heading_trace import Record
from frontier_chain import Chain,np
from phase_advance import FinalDescent
from confirm_watch import atomic,read
from packing_slots import alive
ROOT=Path('out/recheck/frontier-chain')
def trial(i):
    assert __debug__ and alive() and not any((p/'STOP').exists() for p in [ROOT,ROOT.parent])
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    policy,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    if spec['bounded']:policy.finish.sponge=FinalDescent()
    agent=Chain(policy)
    wrapped=Record(agent)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    wrapped.save(folder/'robot.npz',4)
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
    assert idx==result['steps'] and idx==spec['steps'] or (idx==result['steps'] and result['complete'])
    np.savez(folder/'trace.npz',cmd=commands,anchor=np.asarray(agent.anchor.log))
    f=policy.finish
    packed=hits.get('3_part_in_box_stable')
    closed=commands[:,15]<0
    closes=np.flatnonzero(closed & ~np.r_[False,closed[:-1]]).tolist()
    opens=np.flatnonzero(~closed & np.r_[False,closed[:-1]]).tolist()
    first_permit=next((t for t,_,v in policy.guard_log if v),None)
    actual_close=f.close_tick if f.close_tick in closes else None
    release=policy.release_tick if policy.release_tick in opens else None
    grasp=policy.grasp_tick if policy.grasp_tick in closes else None
    lid=hits.get('1b_lid_stable_open')
    lift=hits.get('2_part_lifted_1cm')
    verified=bool(None not in (lid,lift,grasp,policy.carry_tick,release,packed,first_permit)
              and agent.confirmed and first_permit<=grasp<policy.carry_tick<release
              and lid<=first_permit/50 and grasp/50<lift<release/50<=packed)
    unsupported=f.allow_tick is not None and (not verified or packed>f.allow_tick/50)
    pickup=hits.get('4a_sponge_picked_up')
    w=agent.wipe
    armed=bool(w and w.armed)
    valid=bool(armed and agent.start is not None and not unsupported and verified and
               pickup is not None and actual_close is not None and f.allow_tick is not None and
               f.allow_tick<=actual_close and actual_close/50<pickup<agent.start/50)
    lost=w.failed if w else None
    if agent.gate:
        for sample in agent.gate.samples:
            if sample['state']=='lost':
                lost=sample['tick'] if lost is None else min(lost,sample['tick'])
                break
    onset=max(0,lost-12) if lost is not None else None
    faces=[k for k,t in hits.items() if valid and k.startswith('4b_wipe_') and t>=agent.start/50+.5
           and (agent.block is None or t<agent.block['tick']/50) and (onset is None or t<onset/50)]
    withdrawal=getattr(agent.anchor,'withdraw',None)
    retained=bool(valid and onset is None and withdrawal is not None and agent.gate.retained()
                  and idx>=agent.start+(withdrawal+16)*4)
    if agent.gate:atomic(folder/'wrist.json',json.dumps(agent.gate.samples))
    row=dict(scene=spec['scene'],bounded=spec['bounded'],assisted=False,development=True,
        checkpoint_step=step,old_grasp=grasp,release=release,permit=f.allow_tick,sponge_close=actual_close,
        requested_sponge_close=f.close_tick,first_permit=first_permit,armed=armed,loss_onset=onset,
        withdraw_index=withdrawal,retained_candidate=retained,
        verified_pack=verified,unsupported=unsupported,verified_lift=valid,contact=faces,
        floor_start=agent.start,stop=agent.block,events=hits,**result)
    atomic(folder/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']))

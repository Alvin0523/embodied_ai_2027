"""Isolate feedback on the first drive and log counterfactual base commands."""
from pathlib import Path
import json, hashlib, os, random, numpy as np
from night_start import allowed
from confirm_watch import read,atomic
from night_pose import Steer
ROOT=Path('out/recheck')/os.environ.get('ECM_EXPERIMENT','night-pose')
CAMS=['first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb']
class Fingerprint:
    def __init__(self,model):
        self.model=model
        self.rows=[]
    def predict(self,obs):
        k=len(self.rows)
        if k<41:
            parts=[hashlib.sha256(np.ascontiguousarray(obs[x])).hexdigest()[:24] for x in CAMS+['joint_pos','eef_pos','eef_quat']]
            im=obs[CAMS[0]]
            self.rows.append(dict(tick=4*k,hashes=parts,background=im[140:165,510:600].mean((0,1)).tolist()))
        return self.model.predict(obs)

def trial(i):
    from approach_confirm import build_policy,run
    from heading_trace import Record
    from frontier_chain import Chain
    from intent_recenter import Recenter
    import torch
    assert __debug__ and allowed(ROOT)
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    def seed():
        random.seed(2812)
        np.random.seed(2812)
        torch.manual_seed(2812)
        torch.cuda.manual_seed_all(2812)
    seed()
    policy,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    assert step==13832 and spec['reference']['approach']=='fusion2'
    mode=spec['mode']
    steer=Steer(policy.spatial,mode)
    policy.spatial=steer
    if spec['adjust']:policy.wrist=Recenter(policy.wrist)
    agent=Chain(policy)
    tap=Fingerprint(agent)
    from night_chain import First
    rec=Record(tap)
    wrapped=First(rec,folder)
    seed()
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(folder/'robot.npz',4)
    history=steer.adjust.audit
    atomic(folder/'fingerprint.json',json.dumps(tap.rows))
    atomic(folder/'recenter.json',json.dumps(getattr(policy.wrist,'events',[]),indent=2))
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
    cmd=commands
    p=policy
    closed=cmd[:,15]<0
    closes=np.flatnonzero(closed&~np.r_[False,closed[:-1]]).tolist()
    opens=np.flatnonzero(~closed&np.r_[False,closed[:-1]]).tolist()
    first=closes[0] if closes else None
    permission=next((t for t,_,v in p.guard_log if v),None)
    lid=hits.get('1b_lid_stable_open')
    lift=hits.get('2_part_lifted_1cm')
    packed=hits.get('3_part_in_box_stable')
    pickup=hits.get('4a_sponge_picked_up')
    carry=p.carry_tick
    grasp=p.grasp_tick if p.grasp_tick in closes else None
    release=p.release_tick if p.release_tick in opens else None
    early=any(t is not None and (lid is None or t/50<lid) for t in [first,permission])
    valid=bool(not early and None not in (first,permission,lid,lift,grasp,carry) and
               agent.confirmed and permission<=first<=grasp<carry and grasp/50<lift)
    verified=bool(valid and None not in (release,packed) and carry<release and
                  lift<release/50<=packed and cmd[release,15]>0 and np.all(closed[grasp:release]))
    f=p.finish
    sponge_close=f.close_tick if f.close_tick in closes else None
    unsupported=bool(f.allow_tick is not None and (not verified or packed>f.allow_tick/50))
    after=[s for s in closes if release is not None and s>release]
    if after and (after!=[sponge_close] or f.allow_tick is None or after[0]<f.allow_tick):
        unsupported=True
    sponge=bool(verified and not unsupported and None not in
        (sponge_close,pickup,f.allow_tick,agent.start) and
        release<f.allow_tick<=sponge_close and sponge_close/50<pickup<agent.start/50 and
        agent.gate is not None and np.all(closed[sponge_close:agent.start]))
    retained=bool(sponge and agent.wipe and agent.wipe.armed and agent.wipe.failed is None and
        not agent.block and agent.gate.retained() and '4b_wipe_floor' in hits and
        hits['4b_wipe_floor']>=agent.start/50+.5)
    unsafe=early
    stable=lid
    verified_pack=verified
    verified_sponge=sponge
    if agent.gate:atomic(folder/'wrist.json',json.dumps(agent.gate.samples))
    assert int(read(folder/'run/local-scene.json')['seed'])==spec['scene']
    assert np.array_equal(commands[0],read(folder/'initial.json')['first'])
    atomic(folder/'lid.json',json.dumps(dict(audit=policy.guard.audit,log=policy.guard.log)))
    assert all(not r.get('invalid') for r in history)
    acts=[r for r in history if np.linalg.norm(r['applied'])>1.e-7]
    for r in history:
        assert r['t']<160 and r['t']%4==0
    nominal=commands[0].copy()
    nominal[16:]=history[0]['original']
    row=dict(verified_pack=verified_pack,verified_sponge=verified_sponge,unsupported=unsupported,
        retained_candidate=retained,adjust=spec['adjust'],adjustments=len(getattr(policy.wrist,'events',[])),
        scene=spec['scene'],mode=mode,assisted=False,development=True,checkpoint_step=step,
        transfer=policy.transfer,permission=permission,grasp=grasp,permit=f.allow_tick,sponge_close=sponge_close,floor_start=agent.start,stop=agent.block,first_close=first,premature=unsafe,
        stable=stable,verified_lift=valid,carry=policy.carry_tick,release=policy.release_tick,
        reset_heading=float(np.rad2deg(history[0]['pose'][2])),initial_nominal=nominal.tolist(),
        corrections=len(acts),first_steer=acts[0]['t'] if acts else None,last_steer=acts[-1]['t'] if acts else None,
        events=hits,**result)
    atomic(folder/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':trial(int(os.environ['SLURM_ARRAY_TASK_ID']))

"""Paired live development starts. The policy never receives scene IDs or scores."""
import os,sys,json,hashlib,random
from pathlib import Path
import numpy as np
ROOT=Path("out/recheck/night-chain")
CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')

def read(path):
    return json.loads(path.read_text())

def save(path,data):
    def native(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,default=native,indent=2,allow_nan=False))
    tmp.replace(path)

def plan():
    earlier=read(ROOT.parent/'evening/cross/plan.json')
    rows=[]
    for j,k in enumerate((1,6,12,9)):
        r=earlier[k]
        assert r['scene']==(1217,6361,7061,3269)[j] and r['adjust']
        assert r['reference']['approach']=='fusion2'
        for variant in ['control','both']:
            rows.append(dict(r,steps=6000,variant=variant,pair=j,rng=2801+j))
    return rows

def seed_all(seed,live=False):
    import torch,cv2
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if live:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True

def digest(v):
    x=np.ascontiguousarray(v)
    return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest())

class First:
    """Record exact client observations before the first policy call."""
    keys=(*CAMS,'joint_pos','eef_pos','eef_quat','gripper_pos','actions')
    def __init__(self,record,folder):
        self.record=record
        self.folder=folder
        self.initial=None
    def predict(self,obs):
        if self.initial is None:
            self.initial={k:digest(obs[k]) for k in self.keys}
            out=self.record.predict(obs)
            save(self.folder/'initial.json',dict(observations=self.initial,command=digest(out[0]),
                               first=out[0]))
            return out
        return self.record.predict(obs)

def compare(a,b):
    u=read(a/'initial.json')
    v=read(b/'initial.json')
    x=np.load(a/'trace.npz')['cmd']
    y=np.load(b/'trace.npz')['cmd']
    assert np.array_equal(u['first'],x[0]) and np.array_equal(v['first'],y[0])
    diff=np.max(np.abs(x[:min(len(x),len(y))]-y[:min(len(x),len(y))]),axis=1)
    different=[k for k in First.keys if u['observations'][k]!=v['observations'][k]]
    firsts=lambda d:int(np.argmax(d)) if np.any(d) else None
    return dict(same_initial=not different,changed_observations=different,
                same_first=np.array_equal(x[0],y[0]),max_first=float(diff[0]),
                first_difference=firsts(diff!=0),first_over_tolerance=firsts(diff>1e-5))

def pairs(job):
    plan_rows=read(ROOT/'plan.json')
    for k in range(0,len(plan_rows),2):
        a,b=[job/str(j) for j in (k,k+1)]
        if not all((f/'summary.json').is_file() for f in [a,b]):continue
        left,right=[read(f/'summary.json') for f in [a,b]]
        assert left['pair']==right['pair']==k//2 and left['scene']==right['scene']
        s=compare(a,b)
        intervention=right['first_change']
        changed=s['first_over_tolerance']
        s.update(pair=k//2,scene=left['scene'],candidate_first_change=intervention,
            comparable_to_change=bool(s['same_initial'] and s['same_first'] and
                (changed is None or (intervention is not None and changed>=intervention))))
        save(job/('pair-'+str(k//2)+'.json'),s)
        print(s,flush=True)

def audit(folder,spec,result,p,agent,step,head,intervention,*,assisted=False,details=None):
    cmd=np.concatenate(agent.cmd)[:result['steps']]
    assert np.isfinite(cmd).all() and len(cmd)==result['steps']
    assert int(read(folder/'run/local-scene.json')['seed'])==spec['scene']
    hits={};idx=0
    for line in next(folder.rglob('events.jsonl')).open():
        event=json.loads(line)
        if event['type']=='score_point':hits[event['point']]=event['sim_time_s']
        if event['type']=='action':
            assert np.allclose(cmd[idx],event['values'],atol=1e-5,rtol=1e-5)
            idx+=1
    assert idx==len(cmd) and (idx==spec['steps'] or result['complete'])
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
    np.savez(folder/'trace.npz',cmd=cmd,guard=np.asarray(p.guard_log),anchor=np.asarray(agent.anchor.log),
        rim=np.asarray(p.rim.log),tracker=np.asarray(p.rim.tracker.log),drop=np.asarray(p.drop_gate.log),
        vision=np.asarray(getattr(p.rim,'vision',[])),seat=np.asarray(f.seat.log),
        disc=np.asarray(getattr(f.seat,'disc_log',[])),sponge=np.asarray(f.sponge.history))
    assert np.array_equal(cmd[0],read(folder/'initial.json')['first'])
    save(folder/'interventions.json',intervention)
    save(folder/'recenter.json',getattr(p.wrist,'events',[]))
    if agent.gate:save(folder/'wrist.json',agent.gate.samples)
    history=head.history if head else []
    save(folder/'decisions.json',history)
    row=dict(assisted=assisted,development=True,variant=spec['variant'],scene=spec['scene'],
        mode=spec['mode'],pair=spec['pair'],rng=spec['rng'],adjust=spec['adjust'],
        adjustments=len(getattr(p.wrist,'events',[])),corrections=len(history),
        first_change=min((e['tick'] for e in intervention),default=None),changes=len(intervention),
        checkpoint_step=step,permission=permission,first_close=first,stable=lid,premature=early,
        grasp=grasp,carry=carry,release=release,verified_lift=valid,verified_pack=verified,
        permit=f.allow_tick,sponge_close=sponge_close,verified_sponge=sponge,unsupported=unsupported,
        seat_lost=f.seat.lost,measured_clear=getattr(f.post,'clear',None),calibration=getattr(p.rim,'start',None),
        floor_start=agent.start,retained_candidate=retained,stop=agent.block,events=hits,**result)
    if assisted:
        assert details and 'valid_prefix' in details and not set(details)&set(row)
        row.update(details)
        if not row['valid_prefix']:
            for key in ['verified_lift','verified_pack','verified_sponge','retained_candidate']:
                row[key]=False
    save(folder/'summary.json',row)
    print(row,flush=True)

def trial(i):
    from night_start import allowed
    from approach_confirm import build_policy,run
    from heading_trace import Record
    from frontier_chain import Chain
    from night_chain_policy import install
    from intent_goal_live import Correction
    from intent_recenter import Recenter
    assert __debug__ and allowed(ROOT) and os.environ['ECM_EXPERIMENT']==ROOT.name
    rows=read(ROOT/'plan.json')
    assert rows==plan()
    spec=rows[i]
    job=ROOT/os.environ['SLURM_ARRAY_JOB_ID']
    folder=job/str(i)
    folder.mkdir(parents=True)
    seed_all(spec['rng'],live=True)
    p,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    head=None
    if spec['mode']!='reference':
        head=Correction(spec['mode'])
        p.spatial.corrector=head
    if spec['adjust']:p.wrist=Recenter(p.wrist)
    install(p,spec['variant'])
    agent=Chain(p)
    rec=Record(agent)
    wrapped=First(rec,folder)
    seed_all(spec['rng'],live=True)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(folder/'robot.npz',4)
    actions=list(getattr(p.rim,'events',[]))+list(getattr(p.finish.post,'events',[]))
    for r in p.finish.sponge.audit:
        actions.append(dict(tick=r[0],action='sponge',data=r[1:]))
    audit(folder,spec,result,p,agent,step,head,actions)
    pairs(job)

def main():
    assert __debug__
    if sys.argv[1:]==['--plan']:
        ROOT.mkdir(parents=True,exist_ok=True)
        path=ROOT/'plan.json'
        if path.exists():assert read(path)==plan()
        else:
            assert not (ROOT/'job.id').exists()
            save(path,plan())
        print(path,len(plan()))
    elif sys.argv[1:]==['--check']:
        from night_chain_check import check
        check()
    elif sys.argv[1:]==['--pairs']:
        pairs(ROOT/(ROOT/'job.id').read_text().strip())
    else:
        assert len(sys.argv)==1
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
if __name__=='__main__':main()

"""ASSISTED development comparison. Replay only to a measured carry handoff.

Control and candidate both use the frozen night_chain actors from the first
live placement observation. The handoff monitor can veto a mismatched replay.
It cannot steer or feed any source observation to the live controller.
"""
import os,sys
from pathlib import Path
import numpy as np
import hashlib,json
from night_chain import read,save,seed_all,First,digest,compare,audit,CAMS

ROOT=Path('out/recheck/night-handoff')
EVENING=ROOT.parent/'evening'
SOURCES=('pickup/93685/0','cross/94231/1','repeat/94120/3','compare/93879/5')

def identity(a):
    return digest(a)['sha256']

def load_source(k):
    folder=EVENING/SOURCES[k]
    r=read(folder/'summary.json')
    spec=read(folder.parents[1]/'plan.json')[int(folder.name)]
    assert r['scene']==spec['scene']==read(folder/'run/local-scene.json')['seed']
    assert r['verified_lift'] and not r['assisted'] and not r['premature']
    assert spec['reference']['pack_mode']=='original' and spec['reference']['track_rule']=='continuous'
    cut=r['carry'];close=r['first_close']
    assert close%4==cut%4==0 and close+32<=cut<r['release']
    assert r['stable']<=r['permission']/50<=close/50<r['events']['2_part_lifted_1cm']<cut/50
    with np.load(folder/'trace.npz') as src:
        cmd=src['cmd'][:cut].copy()
        assert src['guard'][close//4,2]==1.
    assert cmd.dtype=='float32' and cmd.shape==(cut,20) and np.isfinite(cmd).all()
    assert (cmd[:close,15]>0).all() and (cmd[close:,15]<0).all()
    with np.load(folder/'robot.npz') as z:
        target={n:z[n][cut//4].copy() for n in ['p','r','g']}
    assert 1.<target['g'][1]<1.66
    info=dict(source=str(folder),scene=r['scene'],cut=cut,close=close,reference=spec['reference'],
          mode='assisted',adjust=False,steps=cut+2200,rng=2981+k,pair=k,assisted=True,
          prefix_sha256=identity(cmd),pose_sha256={n:identity(x) for n,x in target.items()})
    return info,cmd,target

def plan():
    rows=[]
    for k in range(len(SOURCES)):
        info,_,_=load_source(k)
        rows.extend([dict(info,variant=v) for v in ('control','both')])
    return rows

def match(obs,target):
    # A small mismatch is a validity failure rather than a control signal.
    p=np.asarray(obs['eef_pos'][1],float)
    q=np.asarray(obs['eef_quat'][1],float)
    q0=np.asarray(target['r'][1],float)
    dot=abs(q@q0)/(np.linalg.norm(q)*np.linalg.norm(q0)+1e-12)
    angle=float(2*np.arccos(np.clip(dot,0,1)))
    distance=float(np.linalg.norm(p-target['p'][1]))
    g=float(obs['gripper_pos'][1]);diff=abs(g-float(target['g'][1]))
    return dict(distance_m=distance,angle_rad=angle,gripper_delta=diff,gripper=g,
             matched=bool(distance<=.012 and angle<=.08 and diff<=.035 and 1.<g<1.66))

class Handoff:
    def __init__(self,agent,prefix,close,target):
        import torch
        from carry_data import arm_state
        self.agent=agent
        self.prefix=prefix
        self.close=close
        self.target=target
        self.cut=len(prefix)
        self.arm_state=arm_state
        self.torch=torch
        self.last=None
        self.archive=None
        self.assessment=None
        self.valid=False
        self.started=False

    def predict(self,obs):
        a=self.agent
        p=a.p
        t=len(a.cmd)*4
        if a.block is not None:return a.stop(t,'blocked')
        if self.started:return a.predict(obs)
        if t>self.cut:raise RuntimeError('missed handoff')
        q=obs['joint_pos']
        raw=self.torch.as_tensor(q).float()[None]
        pos=self.arm_state(raw)[0,:6].reshape(2,3).numpy()
        grip=float(obs['gripper_pos'][1])
        thumb=obs[CAMS[0]][::8,::8]
        fresh=self.last is not None and not np.array_equal(self.last,thumb)
        self.last=thumb.copy()
        if t>self.close:
            p.rim.observe(q,grip)
        if t<self.cut:
            # Re-observe the head camera at every real sensor update, including
            # the closed-loop lid verifier. A missed close veto stops the replay.
            score,ready=p.guard.update(obs[CAMS[0]])
            permit=bool(ready and t==self.close)
            p.guard_log.append((t,score,int(permit)))
            out=self.prefix[t:t+4].copy()
            if t==self.close:
                if not permit or not fresh or grip>=.45:
                    return a.stop(t,'replay close veto')
                p.authorized=True
                a.early_anchor=t
                a.anchor.observe(obs,out)
            if t>self.close:p.grip_history.append(grip)
            p.trace.append((out.copy(),None,pos.copy()))
            p.cmd.append(self.torch.from_numpy(out.copy()))
            a.history.append((grip,float(obs['eef_pos'][1,2])))
            a.cmd.append(out)
            return out
        assert t==self.cut and len(p.cmd)*4==t and p.carry_tick is None
        self.archive={k:digest(obs[k]) for k in First.keys}
        held=p.held(pos,grip)
        check=match(obs,self.target)
        check.update(fresh=fresh,measured_lift=held,live_grasp=p.grasp_tick,
                    observed_rotation=p.rim.grasp is not None,
                    rise=float(pos[1,2]-p.trace[self.close//4][2][1,2]),
                    recent_grip=p.grip_history[-3:])
        self.assessment=check
        self.valid=bool(check['matched'] and fresh and held and p.grasp_tick==self.close
                   and p.rim.grasp is not None and a.anchor.first is not None
                   and np.array_equal(np.concatenate(a.cmd),self.prefix))
        if not self.valid:return a.stop(t,'invalid live handoff')
        p.carry_tick=t
        self.started=True
        # Never read the prefix or target again after this boundary.
        self.prefix=None
        self.target=None
        self.last=None
        return a.predict(obs)

def verify_after(folder,spec,live):
    """This audit runs only after simulator exit. No scores reach Handoff."""
    issued=np.concatenate(live.agent.cmd)
    prefix=issued[:spec['cut']]
    hits={}
    seen=[]
    for line in next(folder.rglob('events.jsonl')).open():
        e=json.loads(line)
        if e['type']=='score_point':hits[e['point']]=e['sim_time_s']
        elif e['type']=='action' and len(seen)<spec['cut']:seen.append(e['values'])
    sent=np.asarray(seen,dtype='f')
    same=identity(sent)==identity(prefix)==spec['prefix_sha256']
    lid=hits.get('1b_lid_stable_open')
    lift=hits.get('2_part_lifted_1cm')
    carried=bool(None not in (lid,lift) and lid<=spec['close']/50<lift<spec['cut']/50)
    valid=bool(live.valid and same and carried)
    details=dict(valid_prefix=valid,matched_commands=same,physics_before_cut=carried,
            source=spec['source'],cut=spec['cut'],prefix_sha256=identity(prefix),
            sent_sha256=identity(sent),first_live_tick=spec['cut'] if live.started else None,
            assessment=live.assessment,source_close=spec['close'])
    save(folder/'handoff.json',dict(assessment=live.assessment,observations=live.archive))
    return details

def pairs(job):
    for k in range(len(SOURCES)):
        a,b=[job/str(i) for i in (2*k,2*k+1)]
        if not all((f/'summary.json').is_file() for f in [a,b]):continue
        left,right=[read(f/'summary.json') for f in [a,b]]
        assert left['source']==right['source'] and left['cut']==right['cut']
        cut=left['cut']
        s=compare(a,b)
        live=[read(f/'handoff.json')['observations'] for f in [a,b]]
        same=bool(live[0] is not None and live[0]==live[1])
        clean=bool(left['valid_prefix'] and right['valid_prefix'])
        x,y=[np.load(f/'trace.npz')['cmd'] for f in [a,b]]
        initial=float(np.max(np.abs(x[cut]-y[cut]))) if min(len(x),len(y))>cut else None
        change=right['first_change']
        diff=s['first_over_tolerance']
        s.update(pair=k,cut=cut,assisted=True,valid_prefixes=clean,
            same_handoff=same,max_first_live=initial,candidate_first_change=change,
            matched_to_change=bool(clean and same and s['same_initial'] and s['same_first'] and
                 (diff is None or change is not None and diff>=change)),
            changed_before_intervention=bool(diff is not None and (change is None or diff<change)))
        save(job/('pair-'+str(k)+'.json'),s)
        print(s,flush=True)

def trial(i):
    from approach_confirm import build_policy,run
    from frontier_chain import Chain
    from heading_trace import Record
    from night_chain_policy import install
    from night_start import allowed
    assert __debug__ and allowed(ROOT) and os.environ['ECM_EXPERIMENT']==ROOT.name
    rows=read(ROOT/'plan.json')
    spec=rows[i]
    info,prefix,target=load_source(i//2)
    assert spec==dict(info,variant=('control','both')[i%2])
    job=ROOT/os.environ['SLURM_ARRAY_JOB_ID']
    folder=job/str(i);folder.mkdir(parents=True)
    seed_all(spec['rng'],live=True)
    p,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    install(p,spec['variant'])
    agent=Chain(p)
    live=Handoff(agent,prefix,spec['close'],target)
    rec=Record(live)
    wrapped=First(rec,folder)
    print('ASSISTED',i,spec['source'],spec['cut'],spec['variant'],flush=True)
    seed_all(spec['rng'],live=True)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(folder/'robot.npz',4)
    actions=list(getattr(p.rim,'events',[]))+list(getattr(p.finish.post,'events',[]))
    for r in p.finish.sponge.audit:
        actions.append(dict(tick=r[0],action='sponge',data=r[1:]))
    details=verify_after(folder,spec,live)
    audit(folder,spec,result,p,agent,step,None,actions,assisted=True,details=details)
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
        from night_handoff_check import check
        check()
    elif sys.argv[1:]==['--pairs']:
        pairs(ROOT/(ROOT/'job.id').read_text().strip())
    else:
        assert len(sys.argv)==1
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
if __name__=='__main__':main()

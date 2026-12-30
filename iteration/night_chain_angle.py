"""Paired development test of post-release diagonal sponge recognition.

Everything through release stays on the frozen guarded C68 policy. A release
cannot earn autonomous credit in an assisted run. Outcomes are post-run only.
"""
from pathlib import Path
import json,os,sys
import numpy as np
from night_chain import read,save,seed_all,First,audit,compare,digest
from night_chain_angle_policy import AngleSeat,ContinuousSeat
from night_handoff import Handoff,identity,verify_after

BASE=Path('out/recheck')
FRESH=BASE/'night-chain-angle'
REPLAY=BASE/'night-handoff-angle'
SOURCES=('extended/94294/1','generalize/94006/12')

def source(j):
    folder=BASE/'evening'/SOURCES[j]
    row=read(folder/'summary.json')
    config=read(folder.parents[1]/'plan.json')[int(folder.name)]
    close=row['first_close'];cut=row['carry']
    assert row['scene']==config['scene']==read(folder/'run/local-scene.json')['seed']
    assert row['verified_lift'] and not row['assisted'] and not row['premature']
    assert close%4==cut%4==0 and close+32<=cut<row['release']
    assert row['stable']<=row['permission']/50<=close/50<row['events']['2_part_lifted_1cm']<cut/50
    with np.load(folder/'trace.npz') as a:
        prefix=a['cmd'][:cut].copy()
        assert a['guard'][close//4,2]==1.
    assert prefix.dtype=='float32' and prefix.shape==(cut,20) and np.isfinite(prefix).all()
    assert (prefix[:close,15]>0).all() and (prefix[close:,15]<0).all()
    with np.load(folder/'robot.npz') as z:
        target={n:z[n][cut//4].copy() for n in ['p','r','g']}
    assert 1.<target['g'][1]<1.66
    spec=dict(source=str(folder),scene=row['scene'],cut=cut,close=close,reference=config['reference'],
          mode='assisted',adjust=False,steps=cut+1800,rng=3210+j,pair=j,assisted=True,
          prefix_sha256=identity(prefix),pose_sha256={n:identity(x) for n,x in target.items()})
    return spec,prefix,target

def plan(assisted):
    rows=[]
    base=read(BASE/'evening/extended/plan.json')[1]
    assert base['scene']==7621 and base['mode']=='reference' and not base['adjust']
    for j in [0,1]:
        if assisted:
            spec=source(j)[0]
        else:
            spec=dict(base,scene=[7621,3135][j],steps=[7200,4400][j],rng=3110+j,pair=j,assisted=False)
        for variant in ('control','angle'):
            rows.append(dict(spec,variant=variant))
    return rows

class ShadowSeat(AngleSeat):
    """Log counterfactual *vote* differences up to any change in commands."""
    def __init__(self):
        super().__init__()
        self.base=ContinuousSeat()
        self.changes=[]
    def update(self,rgb,q,angle,elapsed):
        old=self.base.update(rgb,q,angle,elapsed)
        new=super().update(rgb,q,angle,elapsed)
        if bool(old)!=bool(new):
            self.changes.append(dict(elapsed=elapsed,action='seat_vote',baseline=bool(old),
                                     candidate=bool(new)))
        return new

def matched(job,assisted):
    for k in [0,1]:
        a,b=[job/str(i) for i in (2*k,2*k+1)]
        if not all((f/'summary.json').is_file() for f in [a,b]):continue
        x,y=[read(f/'summary.json') for f in [a,b]]
        assert x['pair']==y['pair']==k and x['scene']==y['scene']
        stats=compare(a,b)
        if assisted:
            assert x['cut']==y['cut'] and x['source']==y['source']
            h=[read(f/'handoff.json')['observations'] for f in [a,b]]
            cut=x['cut']
            u,v=[np.load(f/'trace.npz')['cmd'] for f in [a,b]]
            stats.update(valid_prefixes=x['valid_prefix'] and y['valid_prefix'],
                     same_handoff=h[0] is not None and h[0]==h[1],
                     first_live_delta=float(np.max(np.abs(u[cut]-v[cut]))))
        change=y['first_change']
        d=stats['first_over_tolerance']
        clean=bool(stats['same_initial'] and stats['same_first'] and
            (not assisted or stats['valid_prefixes'] and stats['same_handoff']) and
            (d is None or (change is not None and d>=change)))
        stats.update(pair=k,scene=x['scene'],assisted=assisted,comparable_to_change=clean,
               candidate_first_vote_change=change,permits=[x['permit'],y['permit']],
               unsupported=[x['unsupported'],y['unsupported']])
        save(job/('pair-'+str(k)+'.json'),stats)
        print(stats,flush=True)

def trial(i,assisted):
    from night_start import allowed
    from approach_confirm import build_policy,run
    from frontier_chain import Chain
    from heading_trace import Record
    from night_chain_policy import install
    root=REPLAY if assisted else FRESH
    rows=read(root/'plan.json')
    assert __debug__ and allowed(root) and rows==plan(assisted)
    assert os.environ['ECM_EXPERIMENT']==root.name
    spec=rows[i]
    job=root/os.environ['SLURM_ARRAY_JOB_ID']
    folder=job/str(i);folder.mkdir(parents=True)
    seed_all(spec['rng'],live=True)
    p,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    install(p,'control')
    if spec['variant']=='angle':p.finish.seat=ShadowSeat()
    agent=Chain(p)
    if assisted:
        info,prefix,target=source(i//2)
        live=Handoff(agent,prefix,spec['close'],target)
    else:live=agent
    rec=Record(live);wrapped=First(rec,folder)
    print('ASSISTED' if assisted else 'FROM RESET',spec['scene'],i,spec['variant'],flush=True)
    seed_all(spec['rng'],live=True)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(folder/'robot.npz',4)
    seat=p.finish.seat
    history=[dict(event,tick=p.release_tick+event['elapsed']) for event in getattr(seat,'events',[])]
    changes=[dict(event,tick=p.release_tick+event['elapsed']) for event in getattr(seat,'changes',[])]
    save(folder/'registration.json',history)
    save(folder/'sponge-interventions.json',p.finish.sponge.audit)
    details=verify_after(folder,spec,live) if assisted else None
    audit(folder,spec,result,p,agent,step,None,changes,assisted=assisted,details=details)
    matched(job,assisted)

def check(assisted):
    root=REPLAY if assisted else FRESH
    assert read(root/'plan.json')==plan(assisted)
    regression=read(FRESH/'aggregate.json')
    assert regression['correct'][1]>regression['correct'][0] and regression['bad'][1]==0
    results=read(FRESH/'recheck.json')
    assert any(x['scene']==7621 and x['valid']==[False,True] for x in results)
    assert any(x['scene']==3135 and x['valid']==[False,True] for x in results)
    for i in (0,1):
        a,b=plan(assisted)[2*i:2*i+2]
        assert b==dict(a,variant='angle')
        if assisted:
            from night_handoff import match
            spec,cmd,target=source(i)
            poses=np.load(Path(spec['source'])/'robot.npz')
            j=spec['cut']//4
            obs=dict(eef_pos=poses['p'][j],eef_quat=poses['r'][j],gripper_pos=poses['g'][j])
            assert match(obs,target)['matched']
            assert not match(dict(obs,gripper_pos=np.array([0.,1.70])),target)['matched']
            original=[]
            for line in next(Path(spec['source']).rglob('events.jsonl')).open():
                e=json.loads(line)
                if e['type']=='action':original.append(e['values'])
                if len(original)==spec['cut']:break
            assert identity(np.array(original,dtype='f'))==spec['prefix_sha256']
    print('PASS CPU',root,'assisted',assisted,regression)

def main(assisted=False):
    root=REPLAY if assisted else FRESH
    assert __debug__
    if sys.argv[1:]==['--plan']:
        root.mkdir(parents=True,exist_ok=True)
        path=root/'plan.json'
        if path.exists():assert read(path)==plan(assisted)
        else:
            assert not (root/'job.id').exists()
            save(path,plan(assisted))
        print(path,len(plan(assisted)))
    elif sys.argv[1:]==['--check']:check(assisted)
    elif sys.argv[1:]==['--pairs']:matched(root/(root/'job.id').read_text().strip(),assisted)
    else:
        assert len(sys.argv)==1
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']),assisted)
if __name__=='__main__':main()

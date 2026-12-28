"""Verify the trajectory study's original and supplementary sampling paths on CPU."""
from pathlib import Path
import torch,hashlib
from generalist_audit import BASE,D,read,write,require
from generalist_audit_draws import CACHE,unpack
from generalist_audit_v3 import digest_file,TRACK

ROOT=BASE/'night-generalist-path-b'
PREVIOUS=BASE/'night-generalist-path'

def corpus():
    subsets={k:BASE/('night-generalist-'+k)/'train' for k in ('edges','approach')}
    expected={k:{r['episode']:r for r in read(p/'index.json')['episodes']} for k,p in subsets.items()}
    buckets=[]
    total_l=total_r=starting=changes=motion=windows=threshold=0
    for r in read(CACHE/'manifest.json'):
        if r['split']!='train':continue
        i=int(r['episode'])
        name=f'{i:03}.pt'
        record=unpack(TRACK/'train'/name)
        assert record['episode']==i and record['split']=='train' and record['action_hash']==r['action_hash']
        parts=[unpack(CACHE/name)]
        matched=not parts[0]['context'][0,18:95].any()
        assert matched==(i in expected['approach'])
        for key,root in subsets.items():
            entry=expected[key].get(i)
            if entry is None:
                assert key=='approach'
                continue
            assert entry['action_hash']==r['action_hash'] and entry['split']=='train'
            if entry['new_windows']==0:continue
            part=unpack(root/'aligned-v1'/name)
            assert part['ix'].tolist()==entry['indices']
            parts.append(part)
        t,e,y,c=[torch.cat([q[k] for q in parts]) for k in ('ix','episode','target','context')]
        assert len(t.unique())==len(t) and (e==i).all() and not any(p['dev'].any() for p in parts)
        feedback=record['feedback']
        assert torch.equal(feedback[t,16:],c[:,95:98])
        assert torch.equal(-feedback[t[:,None]+torch.arange(1,5),14:16],y[:,:4,21:23])
        switches=torch.abs(feedback[t[:,None]+torch.arange(5),14:16].diff(dim=1))>1
        shift=switches.any(dim=(1,2))
        base=t<=160 if matched else torch.zeros_like(t,dtype=torch.bool)
        step=(y[:,3,:6]-y[:,0,:6]).norm(dim=1)
        moving=step>.005
        threshold+=int(((step-.005).abs()<1.e-8).sum())
        for arm in range(2):
            at,j=switches[:,:,arm].nonzero(as_tuple=True)
            events=(t[at]+j).unique()
            grid=(t[at]%4==0)
            assert len(events)==len((t[at][grid]+j[grid]).unique())
            if arm==0:total_l+=len(events)
            else:total_r+=len(events)
        if matched:assert torch.isin(torch.arange(0,161,4),t).all()
        windows+=len(t)
        changes+=int(shift.sum());starting+=int(base.sum());motion+=int(moving.sum())
        buckets.append(torch.stack([e,t,shift.long(),base.long(),moving.long()],1))
    assert len(buckets)==802 and windows==194742
    assert total_l==224 and total_r==10686
    info=dict(windows=windows,episodes=len(buckets),distinct_left_switches=total_l,distinct_right_switches=total_r,
              executed_grip_changes=changes,matched_start_windows=starting,moving=motion,near_motion_cutoff=threshold)
    return buckets,info

def draws(buckets,seed):
    rng=torch.Generator().manual_seed(seed)
    perm=torch.randperm(802,generator=rng).tolist()
    steps=windows=episodes=0
    mask_n=torch.zeros(3,dtype=torch.long)
    digest=hashlib.sha256()
    output={}
    for p in range(12):
        group=perm[p::12]
        block=torch.cat([buckets[j] for j in group])
        n=len(block)
        picks=[torch.arange(n)]
        for j in (2,3,4):
            pool=block[:,j].nonzero().flatten()
            if len(pool):picks.append(pool[torch.randint(len(pool),(n//12,),generator=rng)])
        draw=torch.cat(picks)
        draw=draw[torch.randperm(len(draw),generator=rng)]
        draw=torch.cat([draw,draw[:(-len(draw))%24]])
        require(len(draw.unique())==n,'a sample was skipped')
        selected=block[draw]
        digest.update(selected[:,:2].contiguous().numpy().tobytes())
        mask_n+=selected[:,2:].sum(0)
        steps+=len(draw)//24
        episodes+=len(group)
        windows+=n
        output[str(p+1)]=dict(windows=windows,episodes=episodes,step=steps,examples=steps*24,draw=digest.hexdigest())
    return dict(schedule=output,changes_starts_motion_draws=mask_n.tolist())

def main():
    torch.set_num_threads(1)
    specs=read(ROOT/'plan.json')
    digest=digest_file(ROOT/'plan.json')
    assert all(s['windows']==194742 and s['views']==['edges','approach'] and s['balanced'] and
             s['batch']==24 and s['epochs']==1 for s in specs)
    target=D/'trajectory-draws-b.json'
    if target.exists():
        evidence=read(target)
        assert evidence['plan']==digest
    else:
        buckets,info=corpus()
        evidence=dict(plan=digest,metadata=info,schedules={str(seed):draws(buckets,seed) for seed in (2519,7193)})
        write(target.name,evidence)
    before=read(PREVIOUS/'plan.json')
    assert [{k:v for k,v in row.items() if k!='files'} for row in before]==[
             {k:v for k,v in row.items() if k!='files'} for row in specs]
    assert evidence['schedules']==read(D/'trajectory-draws.json')['schedules']
    assert read(ROOT/'dispatch.json')['entry_hash']==digest_file('iteration/night_generalist_path_fit.py')
    print(evidence['metadata'],flush=True)
    if not (ROOT/'job.id').exists():return
    job=(ROOT/'job.id').read_text().strip()
    checked={}
    for i,spec in enumerate(specs):
        folder=ROOT/job/str(i)
        for name in ('epoch-1-shard-6','epoch-1-shard-12','progress'):
            if not (folder/(name+'.json')).exists():continue
            checkpoint=read(folder/(name+'.json'))
            n=checkpoint['shards_done']
            expected=evidence['schedules'][str(spec['seed'])]['schedule'][str(n)]
            assert all(checkpoint[k]==v for k,v in expected.items()),(i,name,n)
            checked[str(i)]=n
    write(f'trajectory-draws-{job}.json',dict(job=job,checked=checked))
    print(job,checked,flush=True)
if __name__=='__main__':main()


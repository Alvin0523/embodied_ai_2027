"""Check the finite training-only paired extension for public and route policies."""
from night_generalist_alignment_fit import *
def prepare(model_id,job,family,model_index=0,preflight=False,mark=''):
    assert family in ('public','route')
    R=Path('out/recheck')
    parent=R/('night-generalist-'+family)
    root=R/('night-generalist-alignment-'+family+mark)
    assert not (root/'job.id').exists()
    base=read(parent/'plan.json')[model_index]
    assert base['use_world'] and base['frame']=='base' and base['seed']==2519
    warm=parent/str(job)/str(model_index)/'epoch-1-shard-12.pt'
    index=read(BANK/'index.json')
    views=[load(Path(r['path']))for r in index['parts']]
    ds={k:torch.cat([v[k]for v in views])for k in ('episode','ix','keep','early','near','exact','style')}
    bank=Bank(device='cpu',index_hash=PIN)
    assert len(bank)==14188
    deps=[BANK/'index.json',PAIRS/'index.json',PAIRS/'pairs.pt',Path('iteration/generalist_opening_starts.py'),
        Path('iteration/night_generalist_open_fit.py'),Path('iteration/generalist_warpstudy.py'),
        Path('iteration/generalist_public_train.py'),Path('iteration/night_generalist_public_fit.py'),
        Path('iteration/night_generalist_alignment_fit.py'),Path('iteration/generalist_alignment_plan.py')]
    if preflight:
        tr=[r for r in manifest() if r['split']=='train']
        assert subset_world(ds,tr)==len(ds['ix'])
        print('Checked public observations',len(ds['ix']),flush=True)
    else:
        assert int((parent/'job.id').read_text())==job
        summary=read(warm.parent/'summary.json')
        assert summary['episodes']==802 and summary['windows']==366173 and summary['name']==base['name']
        assert summary['draw']==base['expected_draw'] and summary['public_sensor_queries']==366173
        deps+=[warm,warm.with_suffix('.json'),warm.parent/'summary.json']
    files={**base['files'],**{str(f):sha(f) for f in deps}}
    rows=[]
    for seed in (2519,7193):
        n=1600
        idx=draws(seed,n,len(bank))
        assert len(idx.unique())==8*n
        for flag in (True,False):
            label='offset' if flag else 'control'
            name=f"align-{model_id}-{label}-{seed}"
            s=dict(base,name=name,initial_name=base['name'],family=family,warm=str(warm),perturbed=flag,seed=seed,
                  agreement=0.,cohort='uniform',steps=n,examples=32*n,subset_windows=index['n'],subset_measured=index['exact'],
                  files=files,multiplier=.42,pair_hash=signature(idx))
            s.pop('switches')
            q,r=matched(ds,s,'cpu')
            s.update(expected_draw=r['draw'],expected_keep=r['keep_draw'])
            print(name,r['draw'][:9],s['pair_hash'][:9])
            rows.append(s)
        for key in ['expected_draw','expected_keep','pair_hash']:assert rows[-1][key]==rows[-2][key]
    if preflight:return
    root.mkdir(exist_ok=True)
    q=root/'plan.json'
    if q.exists():assert read(q)==rows
    else:atomic(q,json.dumps(rows,indent=2))
if __name__=='__main__':
    torch.set_num_threads(1)
    prepare('public',96155,'public',preflight=True)

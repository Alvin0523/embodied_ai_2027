"""Matched continuation of a completed measured-coordinate V6 warm checkpoint."""
import sys,shutil,json,time
from pathlib import Path
import torch
import generalist_late_data as data
from generalist_late_data import R,ROOT,read,sha,allowed
from generalist_late_plan import check_aux
CODE=Path('iteration')
V10=R/'night-generalist-late-fit'
BASE=R/'night-generalist-measured'
DEST=R/'night-generalist-load-measured'
WARM=BASE/'95893/0/epoch-1-shard-12.pt'
def write(path,contents):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(contents,allow_nan=False,indent=2));temp.replace(path)
def origin():
    assert __debug__ and allowed(DEST) and allowed(ROOT)
    for f,job,entry in [(BASE,95893,'night_generalist_spatial_fit'),(V10,95949,'night_generalist_late_fit')]:
        assert (f/'job.id').read_text().strip()==str(job)
        d=read(f/'dispatch.json')
        assert d['script']==entry and d['entry_hash']==sha(CODE/(entry+'.py'))
        assert d['plan_hash']==sha(f/'plan.json')
    assert sha(V10/'plan.json')=='324bd57ef29e95144b19303fee3239eab8200f52e7087099ff46d98b6742523a'
    src=read(BASE/'plan.json')[0]
    assert src['name']=='measured-grounded-2519' and src['frame']=='base' and not src['prior_pos'] and not src['prior_rot']
    assert src['windows']==366173 and src['schema']=='base-local6' and src['use_prior']
    recipes=read(V10/'plan.json')
    assert len(recipes)==4 and all(r['prior_pos'] and r['prior_rot'] for r in recipes)
    for r in recipes:
        for k,v in src.items():
            if k not in ('seed','files','name','agreement','examples','expected_draw','switches','measured_windows','prior_pos','prior_rot'):
                assert r[k]==v,k
    return src,recipes
def stage(regenerate):
    start=time.time();torch.set_num_threads(2)
    src,recipes=origin()
    if regenerate:
        assert not (DEST/'job.id').exists() and not (DEST/'plan.json').exists()
        DEST.mkdir(exist_ok=True,parents=True)
    a=V10/'held-motion.pt';b=DEST/a.name
    if regenerate and not b.exists():shutil.copyfile(a,b)
    assert sha(a)==sha(b)==recipes[0]['files'][str(a)]
    meta=read(V10/'motion.json')
    assert sha(V10/'motion.json')==recipes[0]['files'][str(V10/'motion.json')]
    meta['files'][str(b)]=meta['files'].pop(str(a))
    if regenerate:write(DEST/'motion.json',meta)
    assert read(DEST/'motion.json')==meta
    data.DEST=DEST
    m=data.build(verify=regenerate)
    verified=[]
    for seed in (2519,7193):
        ix,receipt=data.matched(m,seed,1600)
        compact,batch=data.compact(m,ix)
        check_aux({k:v[batch[0]]for k,v in compact['labels'].items()})
        pair=[v for v in recipes if v['seed']==seed]
        assert len(pair)==2 and [r['relative_loss']for r in pair]==[.55,0.]
        for r in pair:
            assert r['receipt']==receipt and r['expected_keep']==receipt['keep_draw']
            assert r['subset_windows']==compact['n'] and r['subset_measured']==compact['measured']
        verified.append(dict(seed=seed,draw=receipt['draw'],keep=receipt['keep_draw'],n=compact['n']))
    sources=[V10/'plan.json',V10/'dispatch.json',BASE/'plan.json',BASE/'dispatch.json',DEST/'motion.json',b,
            CODE/'night_generalist_load_measured.py',CODE/'night_generalist_late_fit.py',Path(__file__)]
    hashes={str(path):sha(path)for path in sources}
    # Keep every shared training and inference dependency pinned. Replace only the old
    # checkpoint, its receipt, and duplicate motion artifact destinations.
    old=Path(recipes[0]['warm'])
    for k,v in recipes[0]['files'].items():
        if Path(k) in [old,old.with_suffix('.json'),a,V10/'motion.json']:continue
        assert sha(Path(k))==v,k
        if k in hashes:assert hashes[k]==v
        hashes[k]=v
    for k,v in src['files'].items():assert hashes[k]==v,k
    for p in [CODE/'night_generalist_load_measured.py',Path(__file__)]:compile(p.read_text(),str(p),'exec')
    proof=dict(split='train',warm=str(WARM),verified=verified,files=hashes)
    if regenerate:write(DEST/'prepared.json',proof)
    assert read(DEST/'prepared.json')==proof
    print('Matched V10 data, paired training schedules and V6 measured schema verified',verified,round(time.time()-start,2),flush=True)
    return proof
def plan(write_plan):
    if write_plan:assert not (DEST/'plan.json').exists() and not (DEST/'job.id').exists()
    assert WARM.is_file() and (WARM.parent/'summary.json').is_file(),'Wait for complete 95893/0 and its reload receipt'
    src,recipes=origin();proof=stage(False)
    checkpoint=torch.load(WARM,map_location='cpu',weights_only=True,mmap=True)
    assert checkpoint['spec']==src
    z=checkpoint['info'];assert z==read(WARM.with_suffix('.json'))
    assert z['study']=='fit' and z['epochs_completed']==1 and z['shards_done']==z['shards']==12
    assert z['windows']==366173 and z['episodes']==802 and z['name']==src['name'] and z['draw']==src['expected_draw']
    assert z['observer_windows']==src['measured_windows'] and z['examples']==src['examples']
    summary=read(WARM.parent/'summary.json')
    assert summary['checkpoints'][-1]==WARM.stem and all(summary[k]==v for k,v in z.items())
    assert 'metric' not in checkpoint and {'positions','context','projections','stats','block'}<=set(checkpoint)
    for k in ('context','positions','projections','stats','block'):
        assert all(torch.isfinite(t).all()for t in checkpoint[k].values() if torch.is_tensor(t))
    files=proof['files'].copy()
    for p in [WARM,WARM.with_suffix('.json'),WARM.parent/'summary.json',DEST/'prepared.json']:files[str(p)]=sha(p)
    result=[]
    for v in recipes:
        q=dict(v,name=v['name'].replace('late-','late-measured-'),warm=str(WARM),files=files,
               prior_pos=False,prior_rot=False)
        assert {k for k in q if q[k]!=v[k]}=={'name','files','warm','prior_pos','prior_rot'}
        assert q['use_prior'] and q['frame']=='base' and q['agreement']==0.
        result.append(q)
    if write_plan:write(DEST/'plan.json',result)
    assert read(DEST/'plan.json')==result
    print('PASS',DEST,'plan',sha(DEST/'plan.json'),'warm',files[str(WARM)],flush=True)
if __name__=='__main__':
    assert sys.argv[1:]in (['--stage'],['--plan'],['--check'])
    if sys.argv[1]=='--stage':stage(True)
    else:plan(sys.argv[1]=='--plan')


"""Freeze four independent training-only matched continuations on top of 95432/0."""
import sys, time
from generalist_late_data import *
from generalist_late_loss import Auxiliary
CODE=Path('iteration')
WARM=R/'night-generalist-spatial/95432/0/epoch-1-shard-12.pt'
def check_aux(d):
    torch.manual_seed(132)
    head=Auxiliary()
    assert len(d['motion'])==24
    perfect=head.targets(d)
    assert torch.isfinite(perfect).all()
    loss,z=head.fit(perfect,d)
    assert float(loss)==0 and (z[-3:]>0).all()
    changed=perfect.clone()
    changed[:,50+4]+=.8
    changed[:,50+6]+=.7
    v,diag=head.fit(changed,d)
    assert v>0 and diag[5]>0 and diag[6]>0 and diag[1]==0
    zero={k:(torch.zeros_like(v) if k.endswith('_mask')else v)for k,v in d.items()}
    assert head.fit(changed,zero)[0].item()==0
    h=torch.randn(24,16,1024,requires_grad=True)
    y=head(h);y2=h.detach().clone();y2[1::2]*=-1
    assert torch.equal(head(y2),y)
    value,log=head.fit(y,d)
    (0.*value).backward(retain_graph=True)
    assert not h.grad.any() and not head.project[-1].weight.grad.any()
    value.backward()
    assert torch.isfinite(log).all() and h.grad[::2].abs().max()>0 and not h.grad[1::2].any()
    assert head.project[-1].weight.grad[:50].abs().max()>0 and head.project[-1].weight.grad[50:].abs().max()>0
def plan(write):
    assert __debug__ and allowed(DEST) and allowed(ROOT)
    if write:assert not (DEST/'job.id').exists() and not (DEST/'plan.json').exists()
    torch.set_num_threads(2)
    started=time.time()
    dispatch=read(V8/'dispatch.json')
    assert sha(V8/'plan.json')==dispatch['plan_hash'] and sha(CODE/'night_generalist_open_fit.py')==dispatch['entry_hash']
    previous=read(V8/'plan.json')
    assert len(previous)==18 and all(x['warm']==str(WARM) for x in previous)
    base=previous[0]
    files=dict(base['files'])
    assert files[str(WARM)]=='6e5f946c43a437f3f18795c4746bfba46943d1fae9d50fc46c73dd00ebe5d38c'
    for path in [CODE/'generalist_late_data.py',CODE/'generalist_late_loss.py',CODE/'generalist_late_plan.py',
                  CODE/'night_generalist_late_fit.py',DEST/'motion.json',DEST/'held-motion.pt',
                  CLEAR/'index.json',CLEAR/'stats.pt',BANK/'index.json',V8/'plan.json',V8/'dispatch.json']:
        files[str(path)]=sha(path)
    for k,h in files.items():
        p=Path(k);assert sha(p)==h,p
        if p.suffix=='.py':compile(p.read_text(),k,'exec')
    warm=load(WARM)
    assert warm['info']['study']=='fit' and warm['info']['episodes']==802 and warm['info']['windows']==366173
    assert set(warm)>=set(['block','positions','stats','context','projections','spec','info'])
    assert 'metric' not in warm and warm['spec']['name']=='forecast-grounded-2519'
    assert base['windows']==366173 and base['steps']==1600 and base['batch']==24 and base['agreement']==0.
    print('Pinned V6 base, V8 retention plan and training sources. Checking all 32 shards.',flush=True)
    m=build(verify=True);plans=[]
    for seed in (2519,7193):
        b,rec=matched(m,seed,1600)
        assert {s['expected_keep']for s in previous if s['seed']==seed}=={rec['keep_draw']}
        x,batch=compact(m,b)
        assert x['n']<=26117 and x['n']>20000
        d={k:v[batch[0]]for k,v in x['labels'].items()}
        check_aux(d)
        assert (batch.sort(1).values.diff(dim=1)>0).all()
        assert len(torch.unique(x['pairs'][batch[:,:12],0]))==802
        assert len(torch.unique(x['pairs'][batch[:,12:],0]))==216
        for mode,weight in [('motion',.55),('control',0.)]:
            spec=dict(base,seed=seed,cohort='late',name=f'late-{mode}-{seed}',relative_loss=weight,
                  expected_draw=rec['draw'],expected_keep=rec['keep_draw'],receipt=rec,files=files,
                  subset_windows=x['n'],subset_measured=x['measured'])
            for k,v in warm['spec'].items():
                if k not in ['seed','files','name','agreement','examples','expected_draw','switches','measured_windows']:
                    assert spec[k]==v,k
            plans.append(spec)
        assert {k for k,v in plans[-1].items() if plans[-2][k]!=v}=={'name','relative_loss'}
        print('Verified paired seed',seed,x['n'],x['measured'],rec,flush=True)
    # Fail closed on any accidental modification to the decoder, policy or runtime.
    from night_generalist_late_fit import Learner
    from generalist_spatial import Expert
    assert Learner.predict_raw is Expert.predict_raw and Learner.export is Expert.export
    assert Learner.coordinates is Expert.coordinates and Learner.representation is Expert.representation
    assert plans[0]['expected_draw']!=plans[2]['expected_draw']
    if write:
        tmp=DEST/'plan.tmp';tmp.write_text(json.dumps(plans,indent=2,allow_nan=False));tmp.replace(DEST/'plan.json')
    assert read(DEST/'plan.json')==plans
    print('PASS',DEST,sha(DEST/'plan.json'),'elapsed',round(time.time()-started,2),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--plan'],['--check'])
    plan(sys.argv[1]=='--plan')


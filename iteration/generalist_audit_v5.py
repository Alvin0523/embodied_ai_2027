"""CPU-only verifier of the matched V5 fit and unchanged pose policy."""
import torch,sys
from pathlib import Path
from generalist_audit import BASE,D,write,read,require
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import parameter_checks,PINS as P4
from generalist_audit_balance import SCHEDULE,PIN,MIX,OUTPUT
ROOT=BASE/'night-generalist-balance'
ENTRY='iteration/night_generalist_balance_fit.py'
PINS={**P4,SCHEDULE:PIN,ENTRY:'46e5f5090a43c2b46aba7d5a01a7622823b90f2a20a13a074ba80b6928d0fd19',
     'iteration/generalist_balance.py':'53ecc2d5fb67a327dedc6b31bab479ed026eef1fb94758bc0e63d4c2ed6a4f91'}
PLAN='215e07e58a1d8fbcdcbd3d2c6a5458eb3fb77a05d4aa95a906ea2162b726f253'

def design():
    assert digest_file(ROOT/'plan.json')==PLAN
    for path,h in PINS.items():require(digest_file(path)==h,'source drift '+path)
    meta=read(D/'balance-draws.json')
    assert meta['source']==PIN and meta['queries']==digest_file(MIX) and meta['metadata']==digest_file(OUTPUT)
    assert not read(D/'balance-overlap.json')['estimated_until_ready']
    specs=read(ROOT/'plan.json')
    assert len(specs)==8
    for i,(a,b) in enumerate(zip(specs[::2],specs[1::2])):
        assert {k for k in a if a[k]!=b[k]}=={'name','agreement'}
        assert a['agreement']==0. and b['agreement']==.35
        assert a['prior_pos']==a['prior_rot']==(i%2==0)
        assert a['seed']==(2519 if i<2 else 7193) and a['grip_loss']==.25
        assert a['views']==['edges','approach','dense'] and a['windows']==366173
        assert a['schema']=='increments-local6' and a['warp'] and a['use_prior']
        assert a['balanced'] and a['batch']==24 and a['epochs']==1
        assert all(digest_file(k)==v for k,v in a['files'].items())
        final=meta['schedules'][str(a['seed'])]
        expect=final['schedule']['12']
        assert a['expected_draw']==expect['draw'] and a['examples']==expect['examples']
        assert a['switches']==final['right_changes']
    return specs,meta

def receipt():
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==PLAN and r['entry_hash']==PINS[ENTRY] and r['script']=='night_generalist_balance_fit'
    return (ROOT/'job.id').read_text().strip()

def draw(spec,record,meta):
    item=meta['schedules'][str(spec['seed'])]
    s=record['shards_done']
    expected=item['schedule'][str(s)]
    assert all(record[k]==expected[k] for k in ('step','draw','windows','episodes','examples'))
    assert record['pairs']==expected['matched']
    if s==12:assert record['switches']==item['right_changes']

def training(path,complete=True):
    job=receipt()
    require(path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job,'invalid V5 fit')
    specs,meta=design()
    spec=specs[int(path.parent.name)]
    info=read(path.with_suffix('.json'))
    assert info['name']==spec['name']
    draw(spec,info,meta)
    result=parameter_checks(path,spec,info,complete)
    result.update(agreement=spec['agreement'],switches=info['switches'],pairs=info['pairs'])
    return result

def checkpoints():
    job=receipt()
    specs,meta=design()
    results={}
    for i,spec in enumerate(specs):
        folder=ROOT/job/str(i)
        if not (folder/'progress.json').is_file():continue
        info=read(folder/'progress.json')
        draw(spec,info,meta)
        weights={}
        for s in (6,12):
            if info['shards_done']>=s:
                weights[str(s)]=training(folder/f'epoch-1-shard-{s}.pt',s==12)
        results[str(i)]=dict(through=info['shards_done'],checkpoints=weights)
    write(f'balance-training-{job}.json',dict(job=job,cards=results))
    print('Verified',job,{k:v['through']for k,v in results.items()})

def probe():
    # The real fit-only loss, with synthetic deterministic CPU tensors in place
    # of the transformer. No weights or optimizer state are created.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from generalist_balance import Expert
    class Toy:
        cue=type('C',(),{'training':False})
        def representation(self,target,*args):return target
        def coordinates(self,raw,*args):return raw
        def embed(self,d,emb):return None,torch.zeros_like(d['future'])
        def velocity(self,*args):return self.v
    def compute(enabled,weight):
        torch.manual_seed(7103)
        b=24
        d=dict(target=torch.zeros(b,16,24),context=torch.zeros(b,490),feedback=torch.zeros(b,19),
               future=torch.zeros(b,3,11),valid=torch.ones(b,3),adjacent=torch.tensor(enabled))
        obj=Toy()
        obj.spec=dict(agreement=weight,path_loss=.65,future=.35,grip_loss=.25)
        obj.stats=dict(mu=0.,sd=1.,fm=0.,fs=1.,s0=1.,sdiff=1.)
        v=torch.zeros(b,16,24)
        v[0,4:8,22]=.25
        v[2,:4,22]=-.25
        obj.v=v.requires_grad_()
        value=Expert.loss(obj,d)[0]
        return value.detach(),torch.autograd.grad(value,obj.v)[0]
    zero,baseline=compute(True,0.)
    value,grad=compute(False,.35)
    assert torch.equal(value,zero) and torch.equal(grad,baseline)
    value,grad=compute(True,.35)
    expected=torch.zeros_like(grad)
    expected[0,4:8,22]=.35*.5/4
    expected[2,:4,22]=-.35*.5/4
    assert torch.allclose(value-zero,torch.tensor(.35*.125),atol=1.e-6)
    assert torch.allclose(grad-baseline,expected,atol=1.e-7)
    print('Agreement controls agree exactly when inactive. Eight expected active gradient entries.')

if __name__=='__main__':
    torch.set_num_threads(1)
    if '--check' in sys.argv:
        design()
        probe()
    if '--training' in sys.argv:checkpoints()

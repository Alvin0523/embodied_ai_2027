"""Offline receipt and train/dev isolation checks for V10 continuation arms."""
from functools import lru_cache
from pathlib import Path
import torch,numpy as np,sys
from generalist_audit import BASE,D,read,write,require
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import NORM,unpack
import generalist_audit_v6 as warm
from generalist_audit_v8 import mmap
ROOT=BASE/'night-generalist-late-fit'
PLAN='324bd57ef29e95144b19303fee3239eab8200f52e7087099ff46d98b6742523a'
ENTRY='iteration/night_generalist_late_fit.py'
PINS={ENTRY:'4d4db344f6077525859b4746608ab90986a6ab067940747ef1cc52edcf7ee1b5',
   'iteration/generalist_late_data.py':'5142b7c245a1f774e248d002ff1ede27f2ea5df4add105becafa6603896c65bb',
   'iteration/generalist_late_loss.py':'12bb55e20c98f47b50e26e6643e47449ad785356c97410c5089a646b31bd3280',
   'iteration/generalist_late_plan.py':'c04d7fff03773d6b900c7b58e2bbceb68b506622fe2db297fe012287e5c87169'}
def job():return (ROOT/'job.id').read_text().strip()
@lru_cache(maxsize=1)
def design():
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==digest_file(ROOT/'plan.json')==PLAN and r['entry_hash']==PINS[ENTRY]
    assert all(digest_file(p)==h for p,h in PINS.items())
    from generalist_late_data import build,matched,compact
    specs=read(ROOT/'plan.json');assert len(specs)==4
    assert all(digest_file(p)==h for p,h in specs[0]['files'].items())
    d=build(verify='--full' in sys.argv)
    assert d['n']==28262
    source=warm.training(Path(specs[0]['warm']))
    assert source['name']=='forecast-grounded-2519'
    old=warm.design()[0][0]
    ref=read(D/'v8-schedules.json')
    for i,s in enumerate(specs):
        assert s['warm']==specs[0]['warm']and s['files']==specs[0]['files']
        assert s['files'][s['warm']]==source['sha256']
        assert s['seed']==(2519 if i<2 else 7193) and s['relative_loss']==(0. if i%2 else .55)
        assert all(s[k]==v for k,v in old.items()if k not in ['seed','files','name','agreement','examples','expected_draw','switches','measured_windows'])
        assert s['agreement']==0 and s['cohort']=='late'and s['steps']==1600
        if i%2==1:assert {k for k in s if s[k]!=specs[i-1][k]}=={'name','relative_loss'}
        ids,v=matched(d,s['seed'],s['steps'])
        selected,remap=compact(d,ids)
        assert torch.equal(selected['pairs'][remap],d['pairs'][ids])
        assert selected['n']==s['subset_windows'] and selected['measured']==s['subset_measured']
        assert v==s['receipt'] and v['draw']==s['expected_draw']
        assert v['keep_draw']==s['expected_keep']==ref['draws'][str(s['seed'])+'-uniform']['keep_draw']
        assert ids.shape==(1600,24)and len(torch.unique(d['pairs'][ids[:,:12]][:,:,0]))==802
        assert len(torch.unique(d['pairs'][ids[:,12:]][:,:,0]))==216
    return specs
def training(path,complete=True):
    assert path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job()
    s=design()[int(path.parent.name)]
    info=read(path.with_suffix('.json'))
    assert info==read(path.parent/'summary.json')and info['warm']==s['warm']
    assert info['name']==s['name']and info['relative_loss']==s['relative_loss']
    assert info['windows']==s['subset_windows']and info['observer_windows']==s['subset_measured']
    assert all(info[k]==v for k,v in s['receipt'].items())
    assert info['step']==1600 and info['examples']==38400 and info['source_windows']==366173
    assert info['diagnostic_names']==['total','gap','displacement','jaw','duty','speed','slow','gap_weight','held','near']
    proof=parameter_checks(path,s,info,complete)
    return dict(**proof,scene_loss=s['scene_loss'],frame=s['frame'],observer_windows=info['observer_windows'],
           agreement=s['agreement'],switches=info['switches'],pairs=0,cohort=s['cohort'],
           relative_loss=s['relative_loss'],draw=info['draw'],keep=info['keep_draw'])
def checkpoints():
    cards={}
    for i,s in enumerate(design()):
        p=ROOT/job()/str(i)
        if not (p/'summary.json').exists():continue
        proof=training(p/'epoch-1-shard-12.pt')
        cards[str(i)]=dict(through=1,checkpoints={'12':proof})
    write('late-training-check-'+job()+'.json',dict(job=job(),cards=cards))
    print('Verified',job(),list(cards))
def parameter_checks(path,spec,info,complete):
    z=unpack(path)
    require(z['spec']==spec and z['info']==info,'metadata mismatch')
    if complete:require(info['episodes']==802 and info['epochs_completed']==1,'not a full training epoch')
    assert design()[int(path.parent.name)]==spec
    old=mmap(spec['warm'])
    assert set(old)==set(z) and 'metric' not in z
    for block in ('context','positions','projections','block'):
        assert set(old[block])==set(z[block])
        assert any(not torch.equal(old[block][k],v)for k,v in z[block].items()),block
    control=read(D/'trajectory-moments.json')['hashes']
    require(all(digest_file(p)==control[str(p)] for p in NORM),'training statistic file changed')
    ref=warm.moments(spec)
    require(set(ref)==set(z['stats']) and all(torch.equal(v,z['stats'][k]) for k,v in ref.items()),
            'wrong pose moments')
    require(all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()
                for k in ('W','b')),'padding changed')
    require(all(torch.isfinite(v).all() for k in ('projections','positions','block','context')
             for v in z[k].values()),'nonfinite weights')
    require(z['context']['s.0.weight'].shape[1]==510,'wrong prior feature width')
    params=z['context']
    assert params['location.weight'].shape==(3,256)
    assert params['interaction.2.weight'].shape==(90,256)
    assert params['plan.0.weight'].shape==(256,126)
    assert params['visual.0.weight'].shape==(384,3072)
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
           prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
           history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'])



if __name__=='__main__':
    torch.set_num_threads(1)
    if '--check' in sys.argv:print('Validated schedules',len(design()))
    if '--training' in sys.argv:checkpoints()

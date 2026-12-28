"""CPU-only review of V12 controls, measured supervision, cue wiring and actuation."""
import os, numpy as np
os.environ['HF_HUB_OFFLINE']='1'
from generalist_audit_v6 import (BASE,D,NORM,v4,geom,PINS,ENTRY,unpack,
        require,digest_file,torch,sys,Path,read,write,lru_cache,draw)
import generalist_audit_v6 as warm
ROOT=BASE/'night-generalist-support'
LABELS=BASE/'generalist-render/bar-v12'
PLAN='c1b31d4ef900f3470a02977d8119447673029e7e2e11fe19e90e9f1f906eadf9'
ENTRY='iteration/night_generalist_support_fit.py'
PINS={**PINS,ENTRY:'dc06c8a6d4cd44e2fe7da85a64b8838257c5acf31ddc607876bc81fe1e2580c9',
    'iteration/generalist_support.py':'ec203dd785f08607415a48f3933225931e7586d82573a3eec1d4c850090f8a93',
    'iteration/generalist_support_train.py':'46a1fe57805bfcab66149f7cc60ef75c4be318dff6b8ed18e0b06c83e4c8449c',
    'iteration/night_generalist_support_eval.py':'86964d058f0f81307120f6c64f29c800475e7a042ec7e85c643cf7d8fca1bd5f',
    'iteration/night_generalist_pair12.py':'3f8539957da98f500d890fe4610d169a7458400577cc43d1ca08aa18e6db4ed8'}
@lru_cache(maxsize=1)
def design():
    orig,meta=warm.design()
    assert digest_file(ROOT/'plan.json')==PLAN
    assert all(digest_file(f)==h for f,h in PINS.items())
    spec=read(ROOT/'plan.json')
    assert len(spec)==8
    assert all(digest_file(f)==h for f,h in spec[0]['files'].items())
    for i,v in enumerate(spec):
        paired=orig[4*(i//4)]
        assert set(v)-set(paired)=={'contact_loss'}and not (set(paired)-set(v))
        assert {k for k in paired if v[k]!=paired[k]}=={'name','prior_pos','files','agreement'}|({'prior_rot'}if i%2==0 else set())
        assert v['files']==spec[0]['files']and v['agreement']==0
        assert not v['prior_pos']and v['prior_rot']==bool(i%2)and v['contact_loss']==(.45 if i%4<2 else 0)
    return spec,meta

def moments(spec):
    state=v4.pose_stats(spec)
    norms=unpack(geom.STATS)
    for k,m in [('mu','m'),('sd','s')]:
        state[k][:,:6]=norms['meas'+m][:,:6]
        state[k][:,6:18]=norms[('cmd' if spec['prior_rot']else 'meas')+m][:,6:18]
    extra=unpack(warm.LABELS/'stats.pt')
    state.update({k:extra[k]for k in ('se2_mean','se2_std','interactive_mean','interactive_std')})
    return state

def inspect_labels():
    plan=design()[0][0]
    idx=read(LABELS/'index.json')
    train={int(r['episode']):r for r in read(v4.CACHE/'manifest.json')if r['split']=='train'}
    assert len(train)==802
    assert len(idx['records'])==len(set(idx['episodes']))==322
    assert set(idx['episodes'])=={r['episode']for r in idx['records']}
    counts=torch.zeros(3,2,dtype=torch.long)
    n=0;worst=0.;zero=0;absent=0
    for r in idx['records']:
        i=r['episode'];path=LABELS/'train'/f'{i:03}.pt'
        assert r['split']=='train' and r['action_hash']==train[i]['action_hash']
        assert digest_file(path)==plan['files'][str(path)]==r['sha256']
        z=unpack(path)
        assert z['episode']==i and z['action_hash']==r['action_hash']and z['split']=='train'
        ix=z['ix'];assert len(ix)==r['starts'] and ix.unique().numel()==len(ix)
        n+=len(ix)
        a,b,c=[z[k+'_mask']for k in ('bar','pad','offset')]
        assert torch.equal(c,a&b)
        approach=ix<=r['stable_tick']
        assert torch.equal(approach,z['approach_mask'])
        assert torch.equal(a[:,0],approach&z['fixture_valid'])
        assert torch.equal(b[:,0],approach&z['proprio_valid'])
        for j,(name,m)in enumerate(zip(('bar','pad','offset'),(a,b,c))):
            assert torch.equal(m[:,0],m[:,1])and not z[name][~m].count_nonzero()
            assert torch.isfinite(z[name]).all()
            counts[j]+=m.sum(0)
        zero+=int((a[:,0]&~b[:,0]).sum())
        absent+=int((b[:,0]&~a[:,0]).sum())
        if c.any():
            worst=max(worst,float(abs((z['pad']-z['bar']-z['offset'])[c]).max()))
    assert counts.tolist()==[[x,x]for x in (17370,17572,17239)] and n==157567 and worst<1e-6
    result=dict(check=PLAN,episodes=len(idx['records']),queries=n,bars_pads_offsets=counts.tolist(),
        masked_proprio=zero,masked_fixture=absent,maximum_signed_offset_identity_error_metres=worst)
    write('support-labels.json',result)
    print(result)

def wiring():
    from generalist_support import VisualContext,CAMS
    from generalist_spatial_codec import encode,absolute
    assert tuple(CAMS)==('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
    torch.manual_seed(42)
    cue=VisualContext().eval()
    x=torch.randn(3,510);v=torch.randn(3,211,2048)
    im=torch.zeros(3,211,dtype=torch.bool)
    for i in range(3):
        for g in range(3):im[i,2+i+g*68:2+i+g*68+64]=True
    code,aux=cue(x,v,im)
    test=aux[-1]
    assert test.shape==(3,4,2,3)and code.shape==(3,1,1536)
    code.square().sum().backward()
    names=['bars','fingers','local','fusion','pose']
    gg={name:float(getattr(cue,name)[-1].weight.grad.norm())for name in names}
    assert all(np.isfinite(t)and t>0 for t in gg.values())
    changed=[]
    for g in range(4):
        t=x.clone();c=v.clone()
        if g==3:t[0]=torch.randn_like(t[0])
        else:
            ix=im[0].nonzero().flatten()[g*64:g*64+64]
            c[0,ix]=torch.randn_like(c[0,ix])
        y,b=cue(t,c,im)
        assert torch.equal(y[1:],code[1:])and not torch.equal(y[0],code[0])
        diff=(b[-1][0]-test[0]).abs().amax(-1)
        changed.append((diff>1e-5).tolist())
        expected=[[g==0]*2,[g==3]*2,[g==1,g==2],[True,True]]
        assert changed[-1]==expected,changed
    rows=[]
    for pr in (False,True):
        # Use synthetic nonzero poses and an explicit zero previous action at reset.
        a=torch.randn(4,16,24);a[:,:,18:21]*=.25
        q=torch.randn(4,510); prev=torch.randn(4,19);prev[0]=0
        y=absolute(a,q,prev,False,pr,False)
        recovered=absolute(encode(y,q,prev,False,pr,False),q,prev,False,pr,False)
        assert (y-recovered).abs().max()<4e-6
        assert torch.equal(y[:,:,:6],q[:,None,:6]+a[:,:,:6])
        rows.append(float((y-recovered).abs().max()))
    result=dict(check=PLAN,public_token_stage_effects=changed,branches=names,code_gradient_norms=gg,
                roundtrip_errors=rows,scope='Synthetic post-backbone perturbations. Contextual image features may already cross views.')
    write('support-wiring.json',result)
    print(result)

def receipt():
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==PLAN and r['entry_hash']==PINS[ENTRY] and r['script']=='night_generalist_support_fit'
    return (ROOT/'job.id').read_text().strip()

def training(path,complete=True):
    job=receipt()
    require(path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job,'invalid V12 fit')
    specs,meta=design()
    spec=specs[int(path.parent.name)]
    info=read(path.with_suffix('.json'))
    assert info['name']==spec['name']
    draw(spec,info,meta)
    result=parameter_checks(path,spec,info,complete)
    result.update(scene_loss=spec['scene_loss'],frame=spec['frame'],observer_windows=info['observer_windows'],agreement=spec['agreement'],switches=info['switches'],pairs=info['pairs'])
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
    write(f'support-training-{job}.json',dict(job=job,cards=results))
    print('Verified',job,{k:v['through']for k,v in results.items()})

def parameter_checks(path,spec,info,complete):
    z=unpack(path)
    require(z['spec']==spec and z['info']==info,'metadata mismatch')
    if complete:require(info['episodes']==802 and info['epochs_completed']==1,'not a full training epoch')
    assert design()[0][int(path.parent.name)]==spec
    control=read(D/'trajectory-moments.json')['hashes']
    require(all(digest_file(p)==control[str(p)] for p in NORM),'training statistic file changed')
    ref=moments(spec)
    require(set(ref)==set(z['stats']) and all(torch.equal(v,z['stats'][k]) for k,v in ref.items()),
            'wrong pose moments')
    require(all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()
                for k in ('W','b')),'padding changed')
    require(all(torch.isfinite(v).all() for k in ('projections','positions','block','context')
             for v in z[k].values()),'nonfinite weights')
    require(z['context']['s.0.weight'].shape[1]==510,'wrong prior feature width')
    params=z['context']
    assert all(params[k+'.3.weight'].shape==(n,256)for k,n in [('bars',6),('fingers',6),('local',3),('fusion',6),('pose',256)])
    if complete:assert info['support_counts']==[[n,n]for n in (17370,17572,17239,17239)]
    assert params['location.weight'].shape==(3,256)
    assert params['interaction.2.weight'].shape==(90,256)
    assert params['plan.0.weight'].shape==(256,126)
    assert params['visual.0.weight'].shape==(384,3072)
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
           prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
           history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'])


from generalist_audit import actual,action_ledger,context_check,outcome,PROMPT,STOCK,LID
from generalist_audit_v2 import npz
from generalist_audit_v6 import physical

def verify(folder,spec):
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or base mismatch')
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'query schedule')
    require(all(source[k]==spec[k] for k in ('checkpoint','files','sha256')),'manifest mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'runtime source drift')
    proof=training(Path(spec['checkpoint']))
    require(proof['name']==spec['variant'] and proof['episodes']==802,'variant mismatch')
    require(all(proof[k]==source[k] for k in ('history','frame','schema','body_warp','flow_steps','sha256','prior_pos','prior_rot')),
            'checkpoint differs from source')
    summary=read(folder/'summary.json')
    sent,applied,events=actual(folder,spec,summary)
    robot,trace,flow=[npz(folder,k) for k in ('robot','trace','flow')]
    ledger=action_ledger(spec,trace,robot,flow['code'],sent,applied)
    ledger.update(checkpoint=proof,**context_check(robot,flow['context']))
    ledger.update(physical(flow,robot,proof))
    require(ledger['queries']==summary['queries'],'query count')
    details=outcome(sent,events,robot)
    require(all(details[k]==summary[k] for k in ('first_close','closes','opens','premature')),'hand timing')
    require(events.get(LID)==summary['stable'],'stable timing')
    left=np.flatnonzero(sent[:,14]<0)
    details['left_close']=int(left[0]) if len(left) else None
    return dict(folder=str(folder),variant=spec['variant'],scene=spec['scene'],steps=len(sent),events=events,
        rate=spec['rate'],prefix=spec['prefix'],score=len(events),complete=summary['complete'],
        source_reviewed=True,ledger=ledger,outcome=details)



if __name__=='__main__':
    torch.set_num_threads(1)
    if '--full'in sys.argv:inspect_labels()
    if '--wiring'in sys.argv:wiring()
    if '--training' in sys.argv:checkpoints()
    if '--check' in sys.argv:design();print('Verified paired designs')

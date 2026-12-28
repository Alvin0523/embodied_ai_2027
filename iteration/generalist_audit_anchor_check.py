"""Independent audit of measured-reference V6, using unchanged forecast actor."""
import numpy as np
from generalist_audit_v6 import (BASE,D,NORM,v4,geom,PINS,ENTRY,unpack,
        require,digest_file,torch,sys,Path,read,write,lru_cache,draw)
import generalist_audit_v6 as warm
ROOT=BASE/'night-generalist-measured'
PLAN='38e8db306c966d89eba1f8d1a5ddb197348f9f345b4169c7f9be159fad7c8566'
@lru_cache(maxsize=1)
def design():
    orig,meta=warm.design()
    assert digest_file(ROOT/'plan.json')==PLAN
    spec=read(ROOT/'plan.json')
    assert len(spec)==4
    for i,v in enumerate(spec):
        paired=orig[2*i]
        assert set(v)==set(paired)
        assert {k for k in v if v[k]!=paired[k]}=={'name','prior_pos','prior_rot'}
        assert not v['prior_pos']and not v['prior_rot']
    return spec,meta
def moments(spec):
    state=v4.pose_stats(spec)
    if spec['frame']!='increments':
        norms=unpack(geom.STATS)
        tag='meas_tool' if spec['frame']=='wrist' else 'meas'
        for k,m in [('mu','m'),('sd','s')]:state[k][:,:18]=norms[tag+m]
    extra=unpack(warm.LABELS/'stats.pt')
    state.update({k:extra[k]for k in ('se2_mean','se2_std','interactive_mean','interactive_std')})
    return state


def receipt():
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==PLAN and r['entry_hash']==PINS[ENTRY] and r['script']=='night_generalist_spatial_fit'
    return (ROOT/'job.id').read_text().strip()

def training(path,complete=True):
    job=receipt()
    require(path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job,'invalid V6 fit')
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
    write(f'measured-training-{job}.json',dict(job=job,cards=results))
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
    if '--training' in sys.argv:checkpoints()
    if '--check' in sys.argv:design();print('Verified paired designs')

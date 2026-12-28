"""Independent CPU audit of the camera-forecast V7 fit and representation."""
from pathlib import Path
from functools import lru_cache
import torch,numpy as np,sys
import generalist_audit_v4 as v4
import generalist_audit_spatial as geom
from generalist_audit import BASE,D,write,read,require
from generalist_audit_v2 import digest_file
from generalist_audit_balance import SCHEDULE,PIN,MIX,OUTPUT
from generalist_audit_v4 import NORM,unpack
ROOT=BASE/'night-generalist-transport'
LABELS=BASE/'generalist-render/targets-v2'
ENTRY='iteration/night_generalist_transport_fit.py'
PINS={**v4.PINS,**geom.PINS,SCHEDULE:PIN,ENTRY:'daf5108ee71abfa651069ea4cb1da31235f8a60cfd8d65b0ae48c441e0c673b8',
     'iteration/generalist_spatial.py':'df1b6e1d5cf5e88ec8af44e23b17fe0fed28b96da745bb9c9de91ec0ea4bd5c6',
     'iteration/generalist_transport.py':'af0062c3ff57828754e9bacdaa7e53b9466624856e36cc9ae3b4bfe72418874b',
     'iteration/generalist_transport_train.py':'28428aba9e94084c6b4583c344a15b7757f83ec8ce1c110f4d9f651de7b7986f',
     'iteration/generalist_render_verify.py':'1394b5bbf7a56cdffcec5fbcf8a1f027d50cebaa045fd1cab222f7a385e6ad0d'}
PINS.pop('iteration/night_generalist_pose_eval.py')
PLAN='77bf3fab0b8a18eba4819d72bbba7b4fe6eb36457b99eacdbcc352ede1140b99'

@lru_cache(maxsize=1)
def design():
    assert digest_file(ROOT/'plan.json')==PLAN
    for path,h in PINS.items():require(digest_file(path)==h,'source drift '+path)
    meta=read(D/'balance-draws.json')
    assert meta['source']==PIN and meta['queries']==digest_file(MIX) and meta['metadata']==digest_file(OUTPUT)
    probes=read(D/'v7-probes.json')
    counts=probes['labels']['counts']
    assert len(counts)==216 and sum(counts.values())==110013
    assert probes['checks']['nonzero_code_grads'] and probes['checks']['mask']
    assert (BASE/'night-generalist-render-v2/job.id').read_text().strip()=='95331'
    assert read(LABELS/'index.json')['stats_sha256']==digest_file(LABELS/'stats.pt')
    assert read(D/'spatial-moments.json')['stats_sha']==digest_file(geom.STATS)
    specs=read(ROOT/'plan.json')
    assert len(specs)==8
    v6=read(BASE/'night-generalist-spatial/plan.json')
    assert all(digest_file(k)==v for k,v in specs[0]['files'].items())
    assert all(str(LABELS/'train'/f'{int(k):03}.pt')in specs[0]['files']for k in counts)
    for i,a in enumerate(specs):
        assert specs[0]['files']==a['files']
        anchor=v6[0 if i<4 else 4]
        assert {k for k in anchor if anchor[k]!=a[k]}=={'name','files','agreement'}
        assert a['schema']==a['frame']+'-local6' and a['measured_windows']==110013
        assert a['frame']=='base'
        assert a['scene_loss']==.8
        assert a['long_loss']==(.6,.6,.6,0.)[i%4]
        assert a['identity_loss']==(.3,0.,.3,0.)[i%4]
        assert a['grip_sigma']==(0.,0.,.2,0.)[i%4]
        base=specs[i-i%4]
        assert {k for k in a if a[k]!=base[k]}==(
            set(),{'name','identity_loss'},{'name','grip_sigma'},{'name','identity_loss','long_loss'})[i%4]
        assert a['seed']==(2519 if i<4 else 7193)
        assert a['prior_pos'] and a['prior_rot'] and a['agreement']==0.
        assert a['views']==['edges','approach','dense'] and a['windows']==366173
        assert a['warp'] and a['use_prior'] and a['batch']==24 and a['epochs']==1
        final=meta['schedules'][str(a['seed'])]
        expect=final['schedule']['12']
        assert a['expected_draw']==expect['draw'] and a['examples']==expect['examples']
        assert a['switches']==final['right_changes']
    return specs,meta

@lru_cache(maxsize=2)
def measured(seed):
    rows=[r for r in read(v4.CACHE/'manifest.json') if r['split']=='train']
    assert len(rows)==802
    counts=read(D/'v7-probes.json')['labels']['counts']
    p=torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed)).tolist()
    parts=[sum(counts.get(str(rows[j]['episode']),0) for j in p[k::12]) for k in range(12)]
    assert sum(parts)==110013
    return np.cumsum(parts)

def moments(spec):
    state=v4.pose_stats(spec)
    if spec['frame']!='increments':
        norms=unpack(geom.STATS)
        tag='cmd_tool' if spec['frame']=='wrist' else 'cmd'
        for k,m in [('mu','m'),('sd','s')]:state[k][:,:18]=norms[tag+m]
    extra=unpack(LABELS/'stats.pt')
    state.update({k:extra[k]for k in ('se2_mean','se2_std','interactive_mean','interactive_std','long_mean','long_std')})
    count=extra['identity_count'].float()
    w=(count.sum()/count).sqrt()
    state['identity_weight']=w/w.mean()
    return state

def physical(flow,robot,source):
    assert source['schema']==source['frame']+'-local6' and source['body_warp']
    if source['frame']=='increments':return v4.physical(flow,robot,source)
    val=geom.physical(flow,robot,source['prior_pos'],source['prior_rot'],source['frame']=='wrist')
    return dict(schema=source['schema'],**val)


from generalist_audit import actual,action_ledger,context_check,outcome,PROMPT,STOCK,LID
from generalist_audit_v2 import npz
SCRIPT='night_generalist_transport_eval'
PINS['iteration/'+SCRIPT+'.py']='8f504c977f19c0b4c64409039e0de6478a59189575fa4bcddc44a8289b1a3b90'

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


def run(tag):
    require(tag.startswith('night-generalist-') and Path(tag).name==tag,'invalid lane')
    root=BASE/tag
    job=(root/'job.id').read_text().strip()
    dispatch=read(root/'dispatch.json')
    require(dispatch['script']==SCRIPT and digest_file('iteration/'+SCRIPT+'.py')==dispatch['entry_hash'],
            'unrecognized runner')
    require(digest_file(root/'plan.json')==dispatch['plan_hash'],'plan changed')
    rows=[]
    failed={}
    pending=[]
    for i,spec in enumerate(read(root/'plan.json')):
        folder=root/job/str(i)
        if not (folder/'summary.json').exists():
            pending.append(i)
            continue
        try:
            row=verify(folder,spec)
            row['index']=i
            print(job,i,row['variant'],row['scene'],row['score'],row['outcome']['first_close'])
            rows.append(row)
        except Exception as exc:
            failed[str(i)]=type(exc).__name__+' '+str(exc)
    print('pending',pending,'excluded',failed)
    write(f'{tag}-{job}.json',dict(job=job,lane=tag,rows=rows,pending=pending,failed=failed,script=SCRIPT,
        qualified_full=[r['index'] for r in rows if r['complete']],
        stable_without_early_close=[r['index'] for r in rows if LID in r['events'] and not r['outcome']['premature']]))



def receipt():
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==PLAN and r['entry_hash']==PINS[ENTRY] and r['script']=='night_generalist_transport_fit'
    return (ROOT/'job.id').read_text().strip()

def draw(spec,record,meta):
    item=meta['schedules'][str(spec['seed'])]
    s=record['shards_done']
    expected=item['schedule'][str(s)]
    assert all(record[k]==expected[k] for k in ('step','draw','windows','episodes','examples'))
    assert int(measured(spec['seed'])[s-1])==record['observer_windows']
    assert record['pairs']==expected['matched']
    if s==12:assert record['switches']==item['right_changes']

def training(path,complete=True):
    job=receipt()
    require(path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job,'invalid V7 fit')
    specs,meta=design()
    spec=specs[int(path.parent.name)]
    info=read(path.with_suffix('.json'))
    assert info['name']==spec['name']
    draw(spec,info,meta)
    result=parameter_checks(path,spec,info,complete)
    result.update(long_loss=spec['long_loss'],identity_loss=spec['identity_loss'],grip_sigma=spec['grip_sigma'],scene_loss=spec['scene_loss'],frame=spec['frame'],observer_windows=info['observer_windows'],agreement=spec['agreement'],switches=info['switches'],pairs=info['pairs'])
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
    write(f'transport-training-{job}.json',dict(job=job,cards=results))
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
    assert params['travel.3.weight'].shape==(54,256)
    assert params['identity.2.weight'].shape==(4,128)
    assert params['intent.0.weight'].shape==(256,58)
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
           prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
           history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'])


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--training' in sys.argv:checkpoints()
    if '--check' in sys.argv:design();print('Verified measured windows',measured(2519),measured(7193))

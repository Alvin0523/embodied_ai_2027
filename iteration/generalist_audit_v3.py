"""CPU provenance checks for GR00T increments, displacement, velocity and prior actions."""
import sys,torch,numpy as np
from pathlib import Path
from geometry import fk
from generalist_audit import read,write,digest,require,BASE,D,SOURCES,NATIVE,actual,action_ledger,context_check,outcome,PROMPT,STOCK,LID
from generalist_audit_draws import CACHE,unpack
from generalist_audit_v2 import digest_file,npz
from ground_data import load

TRACK=CACHE.parent/'tracks-v1'
DELTA='deltaXYZ-absolute6'
INC='increments-absolute6'
SCRIPT='night_generalist_trajectory_eval'
PINS={**SOURCES,**NATIVE['night_generalist_eval'],
    'iteration/generalist_trajectory.py':'e04ea8f3c817f49179f4ee85894586b29712ad303a322c45ee0d38f0c5f11cbd',
    'iteration/night_generalist_trajectory_eval.py':'26d81a82994100413bddf73ac9c1186c94f65074644c68761ff8a6363ad88fb8',
    'iteration/generalist_trajectory_codec.py':'1a00b33e9e5bddc6ff2871b4d7639f94f3949d127eacc305fe8d808817ef4a84',
    'iteration/generalist_body.py':'edebd19d162304445a4539d24aea3010d8afdfbaa949f4881ad7a2c5b54754bc',
    'iteration/generalist_displacements.py':'66a3dbdfcc7d1f8f4bfd56ce2732723d01375b05f8cf62cb2e90ebacac6a04fa'}
PINS.pop('iteration/night_generalist_eval.py')
NORM=[CACHE/'stats.pt',CACHE.parent/'displacement-stats.pt',TRACK/'motion.pt',TRACK/'stats.pt',TRACK/'body.pt']

def prior_features(previous,positions):
    xyz=previous[:,[0,1,2,7,8,9]]
    gap=xyz-positions
    missing=(previous==0).all(1)
    gap[missing]=0
    return np.concatenate((gap,previous[:,14:16]),axis=1)

def units(v):
    return v+.04*v/(.01+abs(v))

def physical(flow,robot,schema,warp):
    require(schema in (INC,DELTA) and type(warp)==bool,'model coordinates')
    x=flow['context']
    prior=flow['prior']
    require(prior.shape==robot['prev'].shape and prior.dtype==np.float32 and
            np.array_equal(prior,robot['prev']),'prior feedback differs from measured record')
    require(not prior[0].any() and np.all(np.linalg.norm(prior[1:,3:7],axis=1)>.999),'missing or bad prior')
    fk0=fk(torch.from_numpy(robot['q']))[:,0,:,:3,3].reshape(len(x),6).numpy()
    features=prior_features(prior,fk0)
    require(not features[0].any() and np.isfinite(features).all(),'prior feature reset')
    code=flow['code']
    raw=flow['raw']
    require(raw.shape==code.shape==(len(x),16,24) and raw.dtype==code.dtype==np.float32 and
            np.isfinite(raw).all() and np.isfinite(code).all(),'invalid 24D prediction')
    # Compute the expected anchored translation independently in double precision.
    xyz=raw[:,:,:6].astype(float)
    if schema==INC:xyz=xyz.cumsum(axis=1)
    expected=xyz+fk0[:,None]
    err=float(abs(expected-code[:,:,:6]).max())
    require(err<1.e-6,'translation decode mismatch')
    # Deployed inversion uses a quadratic root. Test by forward mapping the command.
    v=code[:,:,18:21]
    mismatch=float(abs((units(v.astype(float)) if warp else v)-raw[:,:,18:21]).max())
    require(mismatch<1.e-6 if warp else mismatch==0,'base velocity inverse mismatch')
    require(np.array_equal(raw[:,:,6:18],code[:,:,6:18]) and np.array_equal(raw[:,:,21:],code[:,:,21:]),
            'rotation, grip or wheel null changed')
    return dict(schema=schema,body_warp=warp,raw_sha256=digest(raw),prior_sha256=digest(prior),
        prior_features_sha256=digest(features),max_xyz_error=err,max_inverse_velocity_error=mismatch)

def stats():
    """Independently reconstruct measured inputs and moments. No development or sealed payloads."""
    values={'first':[],'later':[],'prior':[],'body':[]}
    fm=torch.zeros(11,dtype=torch.float64)
    fs=fm.clone()
    future_count=0
    frames=0
    prior_error=0.
    matrix=np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],dtype=np.float32)/4
    for row in read(CACHE/'manifest.json'):
        if row['split']!='train':continue
        i=int(row['episode'])
        d=unpack(CACHE/f'{i:03}.pt')
        signals=unpack(TRACK/'train'/f'{i:03}.pt')
        _,cmd,q=load(i)
        require(signals['split']=='train' and signals['episode']==i and signals['action_hash']==row['action_hash']
                and digest(cmd)==row['action_hash'],'training split or data mismatch')
        prev=signals['feedback'].numpy()
        ref=cmd[:-1,:16].copy()
        for j in (3,10):
            rot=ref[:,j:j+4]
            rot/=np.linalg.norm(rot,axis=1,keepdims=True)
        ref=np.concatenate((ref,cmd[:-1,16:20]@matrix),1)
        require(not prev[0].any() and len(prev)==len(cmd),'prior at reset')
        prior_error=max(prior_error,float(abs(prev[1:]-ref).max()))
        require(prior_error<2.e-6,'prior action mismatch')
        ix=d['ix'].numpy()
        x=d['context'].numpy()
        require(np.array_equal(q[ix],x[:,18:95]),'query measurement mismatch')
        p=prior_features(prev[ix],x[:,:6])
        require(not p[0].any(),'nonzero prior observation')
        frames+=len(cmd)
        labels=d['target']
        values['prior'].append(torch.from_numpy(p))
        values['first'].append(labels[:,0,:6]-d['context'][:,:6])
        values['later'].append((labels[:,1:,:6]-labels[:,:-1,:6]).reshape(-1,6))
        values['body'].append(units(labels[:,:,18:21]).reshape(-1,3))
        future=signals['world'][signals['mask']].double()
        future_count+=len(future)
        fm+=future.sum(0)
        fs+=future.square().sum(0)
    assert frames==4064520 and len(values['prior'])==802
    assert sum(len(x) for x in values['prior'])==165913
    errors={}
    shared=unpack(TRACK/'motion.pt')
    for label,k,j,floor in [('first','m0','s0',.006),('later','md','sdiff',.001),
                              ('prior','pm','ps',.006),('body','mu','sd',0.)]:
        data=torch.cat(values[label]).double()
        ref=shared if label!='body' else unpack(TRACK/'body.pt')
        for field,computed in [(k,data.mean(0)),(j,data.std(0).clamp_min(floor))]:
            errors[field]=float(abs(ref[field]-computed.float()).max())
    ref=unpack(TRACK/'stats.pt')
    errors['fm']=float(abs(ref['fm']-(fm/future_count).float()).max())
    errors['fs']=float(abs(ref['fs']-((fs-fm.square()/future_count)/(future_count-1)).sqrt().clamp_min(.02).float()).max())
    require(max(errors.values())<1.e-6,'prior or increment training statistics')
    report=dict(train=802,rows=frames,windows=165913,valid_future_labels=future_count,
        prior_max_error=prior_error,moments_max=errors,hashes={str(p):digest_file(p) for p in NORM})
    write('trajectory-moments.json',report)
    print('Reconstructed',frames,'priors and 802-episode train moments',prior_error,errors,flush=True)


def trained_stats(spec):
    ref={k:v.clone() for k,v in unpack(CACHE/'stats.pt').items() if isinstance(v,torch.Tensor)}
    delta=unpack(CACHE.parent/'displacement-stats.pt')
    motion=unpack(TRACK/'motion.pt')
    forecast=unpack(TRACK/'stats.pt')
    warped=unpack(TRACK/'body.pt')
    for k in ('fm','fs'):ref[k]=forecast[k]
    for k in ('m0','md','s0','sdiff','pm','ps'):ref[k]=motion[k]
    for key,first,rest in (('mu','m0','md'),('sd','s0','sdiff')):
        v=ref[key].repeat(16,1)
        if spec['schema']==INC:
            v[0,:6]=motion[first]
            v[1:,:6]=motion[rest]
        else:
            assert spec['schema']==DELTA
            v[:,:6]=delta[key]
        if spec['warp']:v[:,18:21]=warped[key]
        ref[key]=v
    return ref

def training(path,complete=True):
    root=path.parents[2]
    require(root.parent.resolve()==BASE.resolve() and root.name.startswith('night-generalist-'),'checkpoint path')
    require(path.parents[1].name==(root/'job.id').read_text().strip(),'different fit job')
    plan=read(root/'plan.json')
    dispatch=read(root/'dispatch.json')
    require(dispatch['plan_hash']==digest_file(root/'plan.json'),'fit plan drift')
    spec=plan[int(path.parent.name)]
    require(spec['kind']=='fit' and spec['source']=='native16' and spec['history'],'unexpected architecture')
    payload=unpack(path)
    info=read(path.with_suffix('.json'))
    require(payload['spec']==spec and payload['info']==info and spec['name']==info['name'],'metadata mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'training source drift')
    if complete:require(info['episodes']==802 and info['windows']==spec['windows'] and
            info['shards_done']==12 and info['epochs_completed']==spec['epochs'],'incomplete training')
    if root.name in ('night-generalist-path','night-generalist-path-b'):
        require(root.name=='night-generalist-path-b' and dispatch['script']=='night_generalist_path_fit' and
                dispatch['entry_hash']=='178120f036412ba58c96a7abc41a068cf1baccf46fa315f757508ecd03dd23f9',
                'unreviewed fit launcher or incomplete earlier study')
        schedule=read(D/'trajectory-draws-b.json')
        require(schedule['plan']==dispatch['plan_hash'],'training plan changed')
        expected=schedule['schedules'][str(spec['seed'])]['schedule'][str(info['shards_done'])]
        require(all(info[k]==v for k,v in expected.items()),'unexpected sample order')
    control=read(D/'trajectory-moments.json')['hashes']
    require(all(digest_file(p)==control[str(p)] for p in NORM),'training moments changed')
    ref=trained_stats(spec)
    require(set(ref)==set(payload['stats']) and all(torch.equal(t,payload['stats'][k]) for k,t in ref.items()),
            'incorrect per-horizon normalization')
    proj=payload['projections']
    require(all(not proj['action_decoder.layer2.'+k][...,24:].count_nonzero() for k in ('W','b')),
           'nonzero flow padding')
    require(all(torch.isfinite(v).all() for k in ('projections','positions','block','context')
                for v in payload[k].values()),'nonfinite weights')
    require(payload['context']['s.0.weight'].shape[1]==498,'invalid measurement width')
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
        history=spec['history'],schema=spec['schema'],flow_steps=spec['flow_steps'],body_warp=spec['warp'],
        positions=spec['positions'],use_prior=spec['use_prior'],omit_passive=spec['omit_passive'])

def checkpoints():
    lane=BASE/'night-generalist-path-b'
    job=(lane/'job.id').read_text().strip()
    receipt=read(lane/'dispatch.json')
    assert receipt['script']=='night_generalist_path_fit' and receipt['entry_hash']=='178120f036412ba58c96a7abc41a068cf1baccf46fa315f757508ecd03dd23f9'
    assert receipt['plan_hash']==digest_file(lane/'plan.json')
    out={}
    for i,spec in enumerate(read(lane/'plan.json')):
        folder=lane/job/str(i)
        if not (folder/'progress.json').exists():continue
        info=read(folder/'progress.json')
        schedule=read(D/'trajectory-draws-b.json')
        require(schedule['plan']==receipt['plan_hash'],'training plan changed')
        expected=schedule['schedules'][str(spec['seed'])]['schedule'][str(info['shards_done'])]
        require(all(info[k]==v for k,v in expected.items()),'unexpected sample order')
        cards={}
        for shard in (6,12):
            if info['shards_done']>=shard:
                cards[str(shard)]=training(folder/f'epoch-1-shard-{shard}.pt',complete=shard==12)
        out[str(i)]=dict(through=info['shards_done'],checkpoints=cards)
    write(f'trajectory-training-{job}.json',dict(job=job,cards=out))
    print('Verified',job,{k:v['through'] for k,v in out.items()})

def verify(folder,spec):
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or base mismatch')
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'query schedule')
    require(all(source[k]==spec[k] for k in ('checkpoint','files','sha256')),'manifest mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'runtime source drift')
    proof=training(Path(spec['checkpoint']))
    require(proof['name']==spec['variant'] and proof['episodes']==802,'variant mismatch')
    require(all(proof[k]==source[k] for k in ('history','schema','body_warp','flow_steps','sha256')),
            'checkpoint differs from source')
    summary=read(folder/'summary.json')
    sent,applied,events=actual(folder,spec,summary)
    robot,trace,flow=[npz(folder,k) for k in ('robot','trace','flow')]
    ledger=action_ledger(spec,trace,robot,flow['code'],sent,applied)
    ledger.update(checkpoint=proof,**context_check(robot,flow['context']))
    ledger.update(physical(flow,robot,proof['schema'],proof['body_warp']))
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

def tests():
    # Exercise actual codec implementations against the independent audit.
    from generalist_trajectory_codec import encode,absolute,feedback
    from generalist_body import warp,unwarp
    rng=np.random.default_rng(23267)
    n=20
    state=rng.normal(0,.1,(n,77)).astype('f')
    context=np.zeros((n,490),dtype=np.float32)
    context[:,:6]=fk(torch.from_numpy(state))[:,0,:,:3,3].reshape(n,6).numpy()
    x=torch.from_numpy(context)
    accepted=rng.uniform(-.5,.5,(n,19)).astype('f')
    accepted[:,3:7]=[0,0,0,1]
    accepted[0]=0
    robot=dict(q=state,prev=accepted)
    assert np.array_equal(feedback(x,torch.from_numpy(accepted)).numpy(),prior_features(accepted,context[:,:6]))
    labels=torch.from_numpy(rng.normal(0,.1,(n,16,24)).astype('f'))
    labels[:,:,:6]+=x[:,None,:6]
    count=0
    for schema in (INC,DELTA):
        for warped in (False,True):
            inc=schema==INC
            raw=encode(labels,x,inc)
            if warped:raw[:,:,18:21]=warp(raw[:,:,18:21])
            code=absolute(raw,x,inc)
            if warped:code[:,:,18:21]=unwarp(code[:,:,18:21])
            assert torch.allclose(code,labels,atol=5.e-7)
            flow=dict(raw=raw.numpy(),code=code.numpy(),prior=accepted.copy(),context=context)
            physical(flow,robot,schema,warped)
            for key,element in [('raw',(7,3,0)),('raw',(9,8,5)),('code',(2,15,5)),
                    ('code',(7,2,8)),('raw',(3,1,16)),('raw',(8,1,18)),('code',(6,0,20)),
                    ('raw',(6,4,21)),('code',(5,5,22)),('raw',(3,4,23)),('prior',(0,0)),('prior',(8,15))]:
                data=flow[key]
                old=data[element].copy()
                data[element]+=.01
                try:physical(flow,robot,schema,warped)
                except ValueError:count+=1
                else:raise AssertionError('corruption accepted')
                finally:data[element]=old
    assert count==48
    print('Passed four representation combinations and rejected',count,'altered command or prior observations.')

if __name__=='__main__':
    torch.set_num_threads(1)
    for k,v in PINS.items():require(digest_file(k)==v,'unreviewed source '+k)
    for arg in sys.argv[1:]:
        if arg=='--check':tests()
        elif arg=='--stats':stats()
        elif arg=='--training':checkpoints()
        elif arg.endswith('.pt'):print(training(Path(arg)))
        else:run(arg)


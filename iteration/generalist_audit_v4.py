"""Offline CPU verification of local wrist coordinates and all observed commands."""
from pathlib import Path
import sys,numpy as np,torch
from scipy.spatial.transform import Rotation
from generalist_audit import BASE,D,write,read,digest,require,actual,action_ledger,context_check,outcome,PROMPT,STOCK,LID
from generalist_audit_v2 import digest_file,npz
from generalist_audit_v3 import TRACK,CACHE,unpack,DELTA,NORM,units,trained_stats as old_stats,PINS as V3
from geometry import fk

ROOT=BASE/'night-generalist-pose-b'
SCRIPT='night_generalist_pose_eval'
STATS=TRACK/'poses.pt'
SCHEMA='increments-local6'
PINS={**V3,
   'iteration/generalist_pose.py':'f968e76e9e243aa121364da32e0be9068b611ecc688e3a12d20bcdec57e8f266',
   'iteration/generalist_pose_codec.py':'77770e3ee5110e6a59b92fce15f00e2b6e8fefc1d8b28673b70f6dd53dde33ab',
   'iteration/night_generalist_pose_eval.py':'20fb30392d7f2047207d1a15d0498f40c0b62a672666f3304a1949def6a19040',
   'iteration/night_generalist_pose_b_fit.py':'583960de6938873510beeeac0638d78f13a9c472be95d20a1d442a0d77c5e1f8'}
PINS.pop('iteration/night_generalist_trajectory_eval.py')

def six_to_rotation(d):
    # Independent double-precision Gram-Schmidt. A singular input is an audit failure.
    u=d.astype(float).reshape(*d.shape[:-1],2,2,3)
    def normalize(a):
        radius=np.linalg.norm(a,axis=-1,keepdims=True)
        require((radius>1.e-7).all(),'degenerate rotation')
        return a/radius
    i=normalize(u[...,0,:])
    k=normalize(np.cross(i,u[...,1,:]))
    j=np.cross(k,i)
    return np.stack((i,j,k),axis=-2)

def flatten(R):
    return R[...,:2,:].reshape(*R.shape[:-3],12)

def bases(raw_q,prior,at_reset):
    o=fk(torch.from_numpy(raw_q))[:,0].numpy().astype(float)
    p=o[:,:,:3,3].reshape(len(o),6)
    r=o[:,:,:3,:3]
    u=prior[:,[0,1,2,7,8,9]].astype(float)
    quat=prior[:,:14].reshape(len(prior),2,7)[:,:,3:].astype(float)
    require(np.all(prior[at_reset]==0),'nonzero reset prior')
    require(np.allclose(np.linalg.norm(quat[~at_reset],axis=-1),1.,atol=2.e-6),'invalid prior pose')
    u[at_reset]=p[at_reset]
    v=r.copy()
    v[~at_reset]=Rotation.from_quat(quat[~at_reset].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    return p,r,u,v

def physical(flow,robot,source):
    code=flow['code']
    raw=flow['raw']
    prior=flow['prior']
    n=len(robot['q'])
    require(source['schema']==SCHEMA and source['body_warp'] is True and
            all(type(source[k])==bool for k in ('prior_pos','prior_rot')),'coordinate spec')
    require(raw.dtype==code.dtype==prior.dtype==np.float32 and
            raw.shape==code.shape==(n,16,24) and np.isfinite(raw).all() and np.isfinite(code).all(),'prediction ledger')
    require(prior.shape==(n,19) and np.array_equal(prior,robot['prev']),'previous command drift')
    p,r,u,v=bases(robot['q'],prior,np.arange(n)==0)
    origin=u if source['prior_pos'] else p
    basis=v if source['prior_rot'] else r
    xyz=raw[:,:,:6].astype(float).cumsum(axis=1)+origin[:,None]
    rotation=basis[:,None]@six_to_rotation(raw[:,:,6:18])
    delta=float(abs(xyz-code[:,:,:6]).max())
    angular=float(abs(flatten(rotation)-code[:,:,6:18]).max())
    body=float(abs(units(code[:,:,18:21].astype(float))-raw[:,:,18:21]).max())
    require(delta<1.e-6,'wrong xyz anchor or increments')
    require(angular<4.e-6,'wrong orientation anchor or composition')
    require(body<1.e-6,'incorrect base velocity inversion')
    require(np.array_equal(raw[:,:,21:24],code[:,:,21:24]),'grip or wheel-null mismatch')
    return dict(schema=SCHEMA,raw_sha256=digest(raw),prior_sha256=digest(prior),
            max_xyz_error=delta,max_rotation_error=angular,max_body_error=body)

def stats():
    sums={};squared={};n=0
    def update(k,x):
        sums[k]=sums.get(k,0)+x.sum(axis=0)
        squared[k]=squared.get(k,0)+np.square(x).sum(axis=0)
    for row in read(CACHE/'manifest.json'):
        if row['split']!='train':continue
        i=int(row['episode'])
        d=unpack(CACHE/f'{i:03}.pt')
        track=unpack(TRACK/'train'/f'{i:03}.pt')
        assert track['split']=='train' and track['action_hash']==row['action_hash'] and not d['dev'].any()
        ix=d['ix']
        prior=track['feedback'][ix].numpy()
        y=d['target'].numpy()
        x=d['context'].numpy()
        p,r,u,v=bases(x[:,18:95],prior,ix.numpy()==0)
        target=six_to_rotation(y[:,:,6:18])
        n+=len(y)
        update('p',np.column_stack((u-p,prior[:,14:16],flatten(r.swapaxes(-2,-1)@v))))
        for label,origin,basis in [('meas',p,r),('cmd',u,v)]:
            delta=np.diff(y[:,:,:6].astype(float),axis=1,prepend=origin[:,None])
            local=basis[:,None].swapaxes(-2,-1)@target
            update(label,np.concatenate((delta,flatten(local)),axis=-1))
    saved=unpack(STATS)
    assert n==saved['n']==165913
    errors={}
    for name,val in sums.items():
        avg=val/n
        std=np.sqrt(np.maximum(0.,(squared[name]-val**2/n)/(n-1)))
        if name=='p':std=np.maximum(std,.003)
        else:
            std[:,:6]=np.maximum(std[:,:6],.0015)
            std[:,6:]=np.maximum(std[:,6:],.004)
        for suffix,m in [('s',std),('m',avg)]:
            key=name+suffix
            errors[key]=float(abs(saved[key].numpy()-m).max())
    print('Checked pose moments',n,errors,flush=True)
    require(max(errors.values())<1.e-6,'pose moments mismatch')
    write('pose-moments.json',dict(stats_sha=digest_file(STATS),windows=n,errors=errors))


def pose_stats(spec):
    require(read(D/'pose-moments.json')['stats_sha']==digest_file(STATS),'pose norms changed')
    norms=unpack(STATS)
    src=old_stats(dict(spec,schema=DELTA))
    for key in ('pm','ps'):src[key]=norms[key]
    for key,k in [('mu','m'),('sd','s')]:
        src[key][:,:6]=norms[('cmd' if spec['prior_pos'] else 'meas')+k][:,:6]
        src[key][:,6:18]=norms[('cmd' if spec['prior_rot'] else 'meas')+k][:,6:18]
    return src

def draw(spec,info):
    require(spec['schema']==SCHEMA and spec['views']==['edges','approach'] and spec['warp'] and
            spec['use_prior'] and spec['windows']==194742 and spec['balanced'] and spec['batch']==24 and
            spec['epochs']==1,'unexpected pose experiment')
    schedule=read(D/'trajectory-draws-b.json')['schedules']
    expected=schedule[str(spec['seed'])]['schedule'][str(info['shards_done'])]
    require(all(info[k]==v for k,v in expected.items()),'pose study sampled different labels')

def training(path,complete=True):
    if path.parents[2].name=='night-generalist-balance':
        from generalist_audit_v5 import training as balance
        return balance(path,complete)
    require(path.parents[2].resolve()==ROOT.resolve(),'wrong training lane')
    require(path.parents[1].name==(ROOT/'job.id').read_text().strip(),'wrong training job')
    manifest=read(ROOT/'plan.json')
    dispatch=read(ROOT/'dispatch.json')
    require(dispatch['plan_hash']==digest_file(ROOT/'plan.json') and
            dispatch['entry_hash']==PINS['iteration/night_generalist_pose_b_fit.py'],'fit changed')
    spec=manifest[int(path.parent.name)]
    info=read(path.with_suffix('.json'))
    assert info['name']==spec['name']
    draw(spec,info)
    return parameter_checks(path,spec,info,complete)

def parameter_checks(path,spec,info,complete):
    z=unpack(path)
    require(z['spec']==spec and z['info']==info,'metadata mismatch')
    if complete:require(info['episodes']==802 and info['epochs_completed']==1,'not a full training epoch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'fit sources changed')
    control=read(D/'trajectory-moments.json')['hashes']
    require(all(digest_file(p)==control[str(p)] for p in NORM),'training statistic file changed')
    ref=pose_stats(spec)
    require(set(ref)==set(z['stats']) and all(torch.equal(v,z['stats'][k]) for k,v in ref.items()),
            'wrong pose moments')
    require(all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()
                for k in ('W','b')),'padding changed')
    require(all(torch.isfinite(v).all() for k in ('projections','positions','block','context')
             for v in z[k].values()),'nonfinite weights')
    require(z['context']['s.0.weight'].shape[1]==510,'wrong prior feature width')
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
           prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
           history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'])

def checkpoints():
    job=(ROOT/'job.id').read_text().strip()
    receipt=read(ROOT/'dispatch.json')
    assert receipt['script']=='night_generalist_pose_b_fit' and receipt['entry_hash']==PINS['iteration/night_generalist_pose_b_fit.py']
    assert receipt['plan_hash']==digest_file(ROOT/'plan.json')
    out={}
    for i,spec in enumerate(read(ROOT/'plan.json')):
        folder=ROOT/job/str(i)
        if not (folder/'progress.json').exists():continue
        info=read(folder/'progress.json')
        draw(spec,info)
        cards={}
        for shard in (6,12):
            if info['shards_done']>=shard:
                cards[str(shard)]=training(folder/f'epoch-1-shard-{shard}.pt',complete=shard==12)
        out[str(i)]=dict(through=info['shards_done'],checkpoints=cards)
    write(f'pose-training-{job}.json',dict(job=job,cards=out))
    print('Verified',job,{k:v['through'] for k,v in out.items()})

def verify(folder,spec):
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or base mismatch')
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'query schedule')
    require(all(source[k]==spec[k] for k in ('checkpoint','files','sha256')),'manifest mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'runtime source drift')
    proof=training(Path(spec['checkpoint']))
    require(proof['name']==spec['variant'] and proof['episodes']==802,'variant mismatch')
    require(all(proof[k]==source[k] for k in ('history','schema','body_warp','flow_steps','sha256','prior_pos','prior_rot')),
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

def tests():
    from generalist_pose_codec import encode,absolute,features
    rng=np.random.default_rng(294)
    n=17
    q=rng.normal(0,.14,(n,77)).astype('f')
    prev=rng.normal(0,.5,(n,19)).astype('f')
    for j in (3,10):prev[:,j:j+4]/=np.linalg.norm(prev[:,j:j+4],axis=1,keepdims=True)
    prev[0]=0
    context=np.zeros((n,490),dtype='f')
    p,r,_,_=bases(q,prev,np.arange(n)==0)
    context[:,:6]=p
    context[:,6:18]=flatten(r)
    y=rng.normal(0,.1,(n,16,24)).astype('f')
    y[:,:,6:18]=flatten(Rotation.random(32*n,random_state=rng).as_matrix().reshape(n,16,2,3,3))
    robot=dict(q=q,prev=prev)
    x=torch.from_numpy(context)
    z=torch.from_numpy(prev)
    target=torch.from_numpy(y)
    reversed_sign=z.clone()
    for j in (3,10):reversed_sign[:,j:j+4]*=-1
    assert torch.equal(features(x,z),features(x,reversed_sign))
    count=0
    for p in (False,True):
        for r in (False,True):
            src=dict(prior_pos=p,prior_rot=r,schema=SCHEMA,body_warp=True)
            raw=encode(target,x,z,p,r)
            code=absolute(raw,x,z,p,r)
            assert torch.allclose(code,target,rtol=1.e-6,atol=4.e-6)
            assert torch.equal(code,absolute(raw,x,reversed_sign,p,r))
            flow=dict(code=code.numpy(),raw=raw.numpy(),context=context,prior=prev.copy())
            physical(flow,robot,src)
            for key,at in [('raw',(3,2,0)),('raw',(0,0,7)),('raw',(5,1,9)),('code',(2,15,12)),
                   ('code',(1,6,17)),('code',(1,6,18)),('raw',(0,6,20)),('raw',(4,7,21)),
                   ('code',(1,6,22)),('code',(7,3,23)),('prior',(0,7)),('prior',(3,10))]:
                data=flow[key]
                old=data[at].copy()
                data[at]+=.01
                try:physical(flow,robot,src)
                except ValueError:count+=1
                else:raise AssertionError('mutation accepted')
                finally:data[at]=old
            for key in ('prior_pos','prior_rot'):
                other=src.copy();other[key]=not src[key]
                try:physical(flow,robot,other)
                except ValueError:count+=1
                else:raise AssertionError('anchor change accepted')
    assert count==56
    print('Verified all four prior/measurement combinations, quaternion signs and 56 corruption probes.')

if __name__=='__main__':
    torch.set_num_threads(1)
    for k,v in PINS.items():require(digest_file(k)==v,'unreviewed source '+k)
    for arg in sys.argv[1:]:
        if arg=='--check':tests()
        elif arg=='--stats':stats()
        elif arg=='--training':checkpoints()
        elif arg.endswith('.pt'):print(training(Path(arg)))
        else:run(arg)


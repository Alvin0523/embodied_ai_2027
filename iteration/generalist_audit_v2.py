"""Verify measured-origin motion ledgers independently, offline, on CPU."""
from pathlib import Path
import os,sys,torch,numpy as np
from geometry import fk
from generalist_audit import (read,write,digest,sha,require,actual,action_ledger,context_check,outcome,
    PROMPT,STOCK,BASE,D,NATIVE,SOURCES,LID)
from generalist_audit_draws import unpack,CACHE

STUDY=BASE/'night-generalist-motion'
STATS=BASE/'generalist/displacement-stats.pt'
SCRIPT='night_generalist_motion_eval'
DELTA='deltaXYZ-absolute6'
ABS='absolute6'
PINS={**SOURCES,**NATIVE['night_generalist_eval'],
    'iteration/generalist_motion.py':'a3c50de5232871ea1d70caf08d19ddd975b9a0065b7bf12532e392106695fc1b',
    'iteration/night_generalist_motion_eval.py':'2af312d7c0d1a10237c3c248e624865dd31ff26ebc543fcab529caab5f45ef4c',
    'iteration/generalist_displacements.py':'66a3dbdfcc7d1f8f4bfd56ce2732723d01375b05f8cf62cb2e90ebacac6a04fa'}
PINS.pop('iteration/night_generalist_eval.py')

def digest_file(path):
    import hashlib
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify_moments():
    allrows=[]
    zeroq=0
    for r in read(CACHE/'manifest.json'):
        if r['split']!='train':continue
        i=int(r['episode'])
        d=unpack(CACHE/f'{i:03d}.pt')
        assert not d['dev'].any() and (d['episode']==i).all()
        c=d['context'][:,:6]
        poses=fk(d['context'][:,18:95])[:,0,:,:3,3].reshape(len(c),-1)
        require(torch.allclose(c,poses,atol=1.e-6,rtol=0),'independent origin mismatch')
        delta=d['target'][...,:6]-poses[:,None]
        require(float(abs(poses[:,None]+delta-d['target'][...,:6]).max())<=2.e-7,'training round trip')
        allrows.append(delta.flatten(0,1).double())
        zeroq+=int(not d['context'][0,18:95].any())
    x=torch.cat(allrows)
    assert len(allrows)==802 and len(x)==2654608 and zeroq==131
    ref=unpack(STATS)
    require(ref['episodes']==802 and ref['training']==165913,'delta training scope')
    delta={}
    for name,calc in [('mu',x.mean(0)),('sd',x.std(0).clamp_min(.012))]:
        delta[name]=float(abs(ref[name]-calc.float()).max())
        require(delta[name]<1.e-6,'training stats '+name)
    result=dict(rows=len(x),resets=zeroq,maximum_difference=delta,stats_sha=digest_file(STATS))
    write('motion-moments.json',result)
    print('Moment audit',result)

def physical(raw,absolute,q,schema):
    require(schema in (DELTA,ABS),'unexpected schema')
    require(raw.shape==absolute.shape==(len(q),16,24) and raw.dtype==absolute.dtype==np.float32,
            'raw shape or type')
    require(np.isfinite(raw).all() and np.array_equal(raw[:,:,6:],absolute[:,:,6:]),'non-xyz channels changed')
    xyz=raw[:,:,:6]
    if schema==DELTA:
        origin=fk(torch.from_numpy(q))[:,0,:,:3,3].reshape(len(q),6).numpy()
        xyz=xyz+origin[:,None,:]
    require(np.array_equal(absolute[:,:,:6],xyz),'wrong coordinate transform')
    return dict(raw_sha256=digest(raw),schema=schema,absolute_xyz_exact=True)

def training(path):
    plan=read(STUDY/'plan.json')
    require(path.parents[2].resolve()==STUDY.resolve(),'checkpoint parent')
    require(path.parents[1].name==(STUDY/'job.id').read_text().strip(),'checkpoint job')
    spec=plan[int(path.parent.name)]
    model=unpack(path)
    info=read(path.with_suffix('.json'))
    require(model['spec']==spec and model['info']==info and spec['name']==info['name'],'checkpoint metadata')
    require(spec['schema'] in (DELTA,ABS),'training schema')
    expected=read(D/'draws.json')['schedules'][str(spec['seed'])][str(info['shards_done'])]
    require(all(info[k]==v for k,v in expected.items()),'unverified training sample')
    expect={k:v.clone() for k,v in unpack(CACHE/'stats.pt').items() if isinstance(v,torch.Tensor)}
    if spec['schema']==DELTA:
        audit=read(D/'motion-moments.json')
        require(audit['stats_sha']==digest_file(STATS),'stats not independently checked')
        ref=unpack(STATS)
        for k in ('mu','sd'):expect[k][:6]=ref[k]
    require(set(expect)==set(model['stats']) and all(torch.equal(v,model['stats'][k])
             for k,v in expect.items()),'normalization drift')
    require(all(not model['projections']['action_decoder.layer2.'+s][...,24:].count_nonzero()
                for s in ('W','b')),'nonzero padding')
    require(all(torch.isfinite(v).all() for key in ('projections','block','context')
                 for v in model[key].values()),'nonfinite weights')
    return dict(sha256=digest_file(path),name=spec['name'],history=spec['history'],flow_steps=spec['flow_steps'],
         episodes=info['episodes'],step=info['step'],schema=spec['schema'],omit_passive=spec['omit_passive'],
         drop_state=spec['drop_state'],unused_decoder_max=0)

def npz(folder,name):
    with np.load(folder/(name+'.npz')) as f:
        return {k:f[k] for k in f.files}

def verify(folder,spec):
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or model changed')
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'observation clock')
    require(all(source[k]==spec[k] for k in ('checkpoint','files','sha256')),'source mismatch')
    require(all(digest_file(k)==v for k,v in spec['files'].items()),'file drift')
    proof=training(Path(spec['checkpoint']))
    require(proof['name']==spec['variant'] and proof['episodes']==802,'variant mismatch')
    require(all(proof[k]==source[k] for k in ('history','schema','flow_steps','sha256')),'model mismatch')
    summary=read(folder/'summary.json')
    sent,applied,events=actual(folder,spec,summary)
    robot,trace,flow=[npz(folder,k) for k in ('robot','trace','flow')]
    ledger=action_ledger(spec,trace,robot,flow['code'],sent,applied)
    ledger.update(checkpoint=proof,**context_check(robot,flow['context']))
    ledger.update(physical(flow['raw'],flow['code'],robot['q'],proof['schema']))
    require(ledger['queries']==summary['queries'],'query count')
    details=outcome(sent,events,robot)
    require(all(details[k]==summary[k] for k in ('first_close','closes','opens','premature')),'grip timing')
    require(events.get(LID)==summary['stable'],'stable timing')
    return dict(folder=str(folder),variant=spec['variant'],scene=spec['scene'],steps=len(sent),events=events,
        rate=spec['rate'],prefix=spec['prefix'],score=len(events),complete=summary['complete'],
        source_reviewed=True,ledger=ledger,outcome=details)


def trained_panels():
    job=(STUDY/'job.id').read_text().strip()
    specs=read(STUDY/'plan.json')
    cards={}
    for i,spec in enumerate(specs):
        folder=STUDY/job/str(i)
        progress=folder/'progress.json'
        if not progress.exists():continue
        card=read(progress)
        expected=read(D/'draws.json')['schedules'][str(spec['seed'])][str(card['shards_done'])]
        require(all(card[k]==v for k,v in expected.items()),'sampling diverged')
        result={}
        for shard in (3,6,12):
            if card['shards_done']>=shard:
                result[str(shard)]=training(folder/f'epoch-1-shard-{shard}.pt')
        cards[str(i)]=dict(through=card['shards_done'],checkpoints=result)
    print('Checked',job,{k:v['through'] for k,v in cards.items()})
    write(f'motion-trained-{job}.json',dict(job=job,rows=cards))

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
    rng=np.random.default_rng(8457)
    q=rng.uniform(-.12,.12,(11,77)).astype('f')
    raw=rng.normal(0,.1,(11,16,24)).astype('f')
    p=fk(torch.from_numpy(q))[:,0,:,:3,3].numpy().reshape(len(q),6)
    n=0
    for name in (ABS,DELTA):
        code=raw.copy()
        if name==DELTA:code[:,:,:6]+=p[:,None]
        physical(raw,code,q,name)
        for pos in (0,5,6,17,18,21,22,23):
            changed=code.copy()
            changed[4,15,pos]+=.01
            try:physical(raw,changed,q,name)
            except ValueError:n+=1
            else:raise AssertionError('failed corruption test')
        if name==DELTA:
            try:physical(raw,code,q[::-1].copy(),name)
            except ValueError:n+=1
            else:raise AssertionError('incorrect frame accepted')
    require(n==17,'corruption probes')
    print('Passed both schema checks and rejected all 17 injected faults.')

if __name__=='__main__':
    torch.set_num_threads(1)
    for k,v in PINS.items():require(digest_file(k)==v,'unreviewed source '+k)
    for tag in sys.argv[1:]:
        if tag=='--check':tests();verify_moments()
        elif tag=='--training':trained_panels()
        else:run(tag)


"""CPU-only independent validation of single-policy GR00T evaluations.

Usage: .train-env/bin/python -B iteration/generalist_audit.py [night-generalist-ref ...]
       .train-env/bin/python -B iteration/generalist_audit.py --check
Only reads completed run artifacts. The evaluator is never imported by a controller.
"""
from pathlib import Path
import hashlib, json, os, sys
from collections import Counter
import numpy as np
import torch
from generalist_codec import decode,accepted,encode,wheel_coordinates,mat

BASE=Path('out/recheck')
D=BASE/'generalist-audit'
PILOT='groot-16demo-1000'
SOURCES={
    'iteration/night_generalist_ref.py':'fa16b45cef87ec6d7e6466b8ee96471040b8108bb6e0d117926708e5aaa92548',
    'eval_galbot.py':'1555d610b69285c3f45dea9f041df95db07264bd56310357bb5121b051bf3a18',
    'train_galbot.py':'f1ff210f5d7e5882ba50b757a4dc8a037b8bfa90849606861f63aca3094b358d',
    'iteration/benchmark.py':'51300a61ab3cfe08c0b8338272880262d752acb8cbfc0aa53faf74425887bf73',
    'iteration/generalist_codec.py':'042fd5095cc9be08521111fbc3769f60754a5371a6eec30ae8ad0f2eaf899854',
}
NATIVE={'night_generalist_eval':{
    'iteration/night_generalist_eval.py':'e03b3e87e28bae9258f6d90a14b3f7faa8826a8b948b95c24a8e51c48e0527c4',
    'iteration/generalist_model.py':'60658e7332d98d8e96b2fd2dff04fe9e68568a5b4d3012f5f5a80db1abee468a',
    'iteration/generalist_data.py':'6d9963a11acf21d50d8be4e8254910c490059f9588d1495bf5834fd375248a39',
    'iteration/joint_features.py':'a5d990114cced1b4298f9506a3b67234f9b29cb98b4f15bdca6c7ca5a755d3e6',
    'iteration/joint_model.py':'b68b39836a887fd01471b773e3664ba6e346a1018c4702f6d760c8db375d8ebb',
    'iteration/ground_native.py':'a8d3b1cb5b22feb767b8e096219c13cd7a50ada2c3ae5ddea065755e707a6a23',
    'iteration/geometry.py':'6158d3326daa02fccc383b42c7c742c6e70377064574ce016454c13db68d46b1',
    'iteration/kinematics.json':'953ab9dfae34fec2d5aeb0c45c12f68be03534d5dec1c8ae5fc4bb181ff84c9c',
    'iteration/ground_data.py':'3ae716764ed085f3eca264688cff9d83b743dae5f3f20ae01a7cca62f9ff2b9b',
}}
PROMPT='Lift the chamber top, extract the large part, pack it into the box, wipe the chamber, unbox and place the replacement, then close and lock the chamber.'
STOCK='pilot/batch-1798098725/checkpoints/001000/pretrained_model'
LID='1b_lid_stable_open'


def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(a):return sha(np.ascontiguousarray(a).tobytes())


def require(ok,message):
    if not ok:raise ValueError(message)


def write(name,data):
    D.mkdir(exist_ok=True,parents=True)
    dest=D/name
    tmp=dest.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    tmp.replace(dest)


def action_ledger(spec,trace,robot,flow,sent,applied):
    rate=spec['rate']
    prefix=spec['prefix']
    require(rate in (30,50) and 1<=prefix<=16,'rate or execution horizon')
    t=np.arange(len(sent))
    clock=t*rate//50
    ids=np.stack((clock//prefix,clock%prefix),1)
    q=np.flatnonzero(np.r_[True,np.diff(ids[:,0])!=0])
    require(np.array_equal(trace['mapping'],ids),'command clock differs from plan')
    require(np.array_equal(robot['tick'],q),'robot recording clock mismatch')
    require(np.issubdtype(trace['mapping'].dtype,np.integer),'fractional action index')
    chunks=trace['chunks']
    cmd=trace['cmd']
    require(chunks.shape==(len(q),16,20) and chunks.dtype==np.float32 and
         np.isfinite(chunks).all(),'all predicted chunks must be finite float32')
    require(cmd.shape==sent.shape==applied.shape==(len(t),20) and cmd.dtype==np.float32,'command shape')
    require(np.array_equal(chunks[ids[:,0],ids[:,1]],cmd),'command override detected')
    require(np.array_equal(cmd,sent),'sent action differs from prediction')
    flow_error=None
    if spec['variant']!=PILOT:
        require(flow is not None,'flow outputs missing')
        require(flow.shape==(len(q),16,24) and flow.dtype==np.float32 and np.isfinite(flow).all(),'invalid raw flow code')
        code=torch.from_numpy(flow)
        # The policy returns de-standardized 24D data. Both hands, both grip
        # scalars and all wheels must follow from the same 16-step predictions.
        reloaded=decode(code,None,'absolute6').numpy()
        flow_error=float(np.abs(reloaded-chunks).max())
        require(flow_error<=2e-5,'flow decode differs from recorded chunk')
        require(np.array_equal(-flow[...,21:23],chunks[...,14:16]),'gripper override detected')
        require(np.array_equal(np.concatenate((chunks[...,:3],chunks[...,7:10]),-1),flow[...,:6]),
                'wrist override detected')
        back=wheel_coordinates(torch.from_numpy(chunks[...,16:20])).numpy()
        require(np.allclose(back,flow[...,[18,19,20,23]],atol=1e-6,rtol=1e-6),'wheel override detected')
    else:
        require(flow is None,'unexpected secondary pilot policy')
    # Recompute the runtime coordinate conversion independently. The simulator
    # normalizes each quaternion. The 20D path does not smooth the four wheels.
    norm=sent.astype(float).copy()
    for start in (3,10):
        v=norm[:,start:start+4]
        mag=np.linalg.norm(v,axis=1,keepdims=True)
        require(np.all(mag>=1.e-6),'invalid quaternion')
        v/=mag
    err=float(np.max(abs(norm-applied)))
    require(err<2e-6,'applied action differs beyond quaternion normalization')
    require(np.max(abs(cmd[:,[0,1,2,7,8,9]]))<=10 and
            np.max(abs(cmd[:,16:]))<=30,'out of range arm or wheel action')
    m=np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],float)
    vel=sent[:,16:]@m/4
    require(np.max(abs(vel))<=10,'out of range base velocity')
    expected=np.c_[norm[:,:16],vel]
    require(np.allclose(expected,accepted(torch.from_numpy(sent)).numpy(),atol=2.e-6,rtol=0),
            'codec disagrees with server convention')
    for k,shape in [('q',(77,)),('p',(2,3)),('r',(2,4)),('g',(2,)),('prev',(19,))]:
        v=robot[k]
        require(v.shape==(len(q),*shape) and v.dtype==np.float32 and np.isfinite(v).all(),'sensor '+k)
    prev=robot['prev']
    require(np.all(prev[0]==0),'nonzero previous action at reset')
    mismatch=float(abs(expected[q[1:]-1]-prev[1:]).max(initial=0.))
    require(mismatch<2e-6,'noncausal or inconsistent previous action')
    hashes=trace['frames']
    require(hashes.shape==(len(q),3) and all(len(s)==64 and set(s)<=set('0123456789abcdef')
                    for s in hashes.flatten()),'camera digest format')
    repeats=(hashes[1:]==hashes[:-1]).sum(0).tolist()
    require(np.all(np.array(repeats)<len(q)-1),'frozen camera throughout trial')
    # Hash equality does not establish whether a controller attended to the image.
    return dict(queries=len(q),query_digest=digest(q),chunks_sha256=digest(chunks),
        code_sha256=digest(flow) if flow is not None else None,issued_sha256=digest(cmd),
        first_rgb=hashes[0].tolist(),repeated_updates=repeats,reset_robot_sha256=sha(b''.join(
         robot[k][0].tobytes() for k in ['q','p','r','g','prev'])),
        maximum_decode_error=flow_error,maximum_applied_error=err,maximum_previous_error=mismatch)


def outcome(a,hits,robot):
    closed=a[:,15]<0
    down=np.flatnonzero(closed & ~np.r_[False,closed[:-1]]).tolist()
    up=np.flatnonzero(~closed & np.r_[False,closed[:-1]]).tolist()
    lid=hits.get(LID)
    first=down[0] if down else None
    early=bool(first is not None and (lid is None or first<round(lid*50)))
    pose=a[:,:14].reshape(len(a),2,7)
    step=np.linalg.norm(np.diff(pose[:,:,:3],axis=0),axis=-1)
    vel=wheel_coordinates(torch.from_numpy(a[:,16:])).numpy()
    yaw=vel[:250,2]
    high=yaw[abs(yaw)>.1]
    g=robot['g'][:,1]
    t=robot['tick']
    attempts=[]
    for j,close in enumerate(down):
        end=up[j] if j<len(up) else len(a)
        i=np.flatnonzero((t>=close)&(t<end))
        loaded=(g[i]>1)&(g[i]<1.665)
        evidence=bool(len(i)>=3 and np.any(loaded[2:]&loaded[1:-1]&loaded[:-2]))
        attempts.append(dict(close=close,end=end,three_loaded_observations=evidence))
    return dict(first_close=first,premature=early,closes=down,opens=up,
                grip_attempts=attempts,right_closed_fraction=float(closed.mean()),
                wrist_tick_mm_p50_p95=(np.quantile(step,[.50,.95],axis=0)*1000).round(2).tolist(),
                yaw_reversals_5s=int(np.sum(high[1:]*high[:-1]<0)))


def actual(folder,spec,summary):
    run=folder/'run'
    path,=run.glob('episodes/*/env_0000/episode_000000/events.jsonl')
    required_seed=spec['scene']
    require(read(run/'local-scene.json')['seed']==required_seed==
         read(path.parents[2]/'run.json')['environment_config']['seed'],'scene mismatch')
    require(summary['scene']==required_seed and summary['variant']==spec['variant'],'variant mismatch')
    required_summary=dict(assisted=False,controller='model-only',prompts=1)
    require(all(summary[k]==v for k,v in required_summary.items()),'not a single autonomous policy')
    require(not any(k in summary for k in ('cut','source','replay','phase','permit','script')),'assisted metadata')
    n=summary['steps']
    require((n==spec['steps'] or summary['complete']) and 0<n<=spec['steps'],'incomplete trial ledger')
    require(spec['rate']==summary['rate'] and spec['prefix']==summary['prefix'],'horizon differs from plan')
    manifest=read(path.parent/'manifest.json')
    require(manifest['recorded_steps']==n and abs(manifest['step_seconds']-.02)<1e-7,'episode clock')
    require(not manifest['video_errors'] and len(manifest['videos'])==3 and
             all(s['frames']>=n for s in manifest['videos'].values()),'recording incomplete')
    result=read(run/'result.json')
    require(result=={k:summary[k] for k in result},'result mismatch')
    require(bool(result['terminated'] or result['truncated'])==result['complete'],'incorrect episode label')
    if result['complete']:require(result['terminated'] or n==45000,'watchdog end is not full duration')
    requests=[]
    actual=[]
    events={}
    for line in path.open():
        event=json.loads(line)
        if event['type']=='action':
            requests.append(event['values'])
            actual.append(event['applied_values'])
            require(event['step']==len(requests) and abs(event['sim_time_s']*50-len(requests))<1e-3,'action clock')
        elif event['type']=='score_point':
            require(event['point'] not in events and abs(event['sim_time_s']*50-len(requests))<1e-3,'point clock')
            events[event['point']]=event['sim_time_s']
        elif event['type']=='simulator_error': raise ValueError('simulator error')
    require(len(requests)==n and events==summary['events'],'action length or points mismatch')
    score=read(path.parent/'score.json')
    metric=read(run/'metrics.json')['chamber_process']
    for src in [score,metric] if not result['complete'] else [score]:
        require(src['process_score']==len(events)==result['score'] and src['points']==summary['points']
               and {k for k,v in src['points'].items() if v}==set(events),'score provenance')
    return np.asarray(requests,np.float32),np.asarray(actual,np.float32),events


def memory(robot):
    """Reconstruct each raw live query from the measured record, with no training model."""
    from geometry import fk
    tick=robot['tick']
    q=robot['q']
    pose=fk(torch.from_numpy(q))[:,0].numpy()
    z=np.column_stack((pose[:,:,:3,3].reshape(len(q),6),pose[:,:,:2,:3].reshape(len(q),12),q,
                       robot['prev'][:,16:19]))
    lags=np.maximum(tick[:,None]-[4,12,32,64],0)
    at=np.searchsorted(tick,lags)
    require(np.array_equal(tick[at],lags),'context lags unavailable')
    return np.column_stack((z,(z[:,None]-z[at]).reshape(len(q),392)))


def context_check(robot,x):
    expected=memory(robot)
    require(x.shape==expected.shape and x.dtype==np.float32,'context shape or type')
    err=float(abs(x-expected).max())
    require(err<1.e-5,'context differs from measured causal history')
    return dict(context_sha256=digest(x),maximum_context_error=err)


def checkpoint(path,extra=None):
    z=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    info=read(path.with_suffix('.json'))
    training=read(path.parents[2]/'plan.json')[int(path.parent.name)]
    require(info==z['info'] and training==z['spec'] and info['name']==training['name'],'checkpoint metadata')
    if extra is not None:
        require(all(info[k]==v for k,v in extra.items()),'draw mismatch')
    stats=torch.load(BASE/'generalist/aligned-v1/stats.pt',weights_only=True,map_location='cpu')
    require(set(z['stats'])=={'mu','sd','hm','hs','fm','fs'} and
            all(torch.equal(v,stats[k]) for k,v in z['stats'].items()),'checkpoint statistics changed')
    output=z['projections']
    tail=[output['action_decoder.layer2.'+key][...,24:] for key in ('W','b')]
    require(all(v.shape[-1]==108 and not v.count_nonzero() for v in tail),'untrained 108-D padding channels')
    require(all(torch.isfinite(t).all() for k in ('projections','block','context') for t in z[k].values()),
            'nonfinite model weights')
    return dict(step=info['step'],name=info['name'],episodes=info['episodes'],unused_decoder_max=0,
                history=training['history'],flow_steps=training['flow_steps'],sha256=sha(path.read_bytes()))


def verify_native(folder,spec,robot,x):
    path=Path(spec['checkpoint'])
    require(spec['rate']==50 and spec['prefix'] in (1,2,4),'incorrect live sample clock')
    source=read(folder/'source.json')
    require(source['prompt']==PROMPT and source['base']==spec['base']==STOCK,'prompt or base changed')
    require(source['schema']=='absolute6','coordinate system')
    require(all(source[k]==spec[k] for k in ('checkpoint','sha256','files')),'manifest mismatch')
    require(all(sha(Path(k).read_bytes())==v for k,v in spec['files'].items()),'runtime source changed')
    proof=checkpoint(path)
    require(proof['name']==spec['variant'] and proof['episodes']==802 and proof['sha256']==source['sha256'],
            'variant, training scope or file hash')
    require(proof['history']==source['history'] and proof['flow_steps']==source['flow_steps'],'model configuration')
    return dict(**context_check(robot,x),checkpoint=proof)


def review(folder,spec,script):
    summary=read(folder/'summary.json')
    sent,applied,hits=actual(folder,spec,summary)
    with np.load(folder/'robot.npz') as f:
        robot={k:f[k] for k in f.files}
    with np.load(folder/'trace.npz') as f:
        trace={k:f[k] for k in f.files}
    code=None
    if (folder/'flow.npz').exists():
        with np.load(folder/'flow.npz') as f:
            code=f['code']
            x=f['context']
    ledger=action_ledger(spec,trace,robot,code,sent,applied)
    if code is not None: ledger.update(verify_native(folder,spec,robot,x))
    details=outcome(sent,hits,robot)
    require(ledger['queries']==summary['queries'],'query counter')
    for key in ('first_close','closes','opens','premature'):
        require(details[key]==summary[key],'hand timing mismatch '+key)
    require(hits.get(LID)==summary['stable'],'stable timing mismatch')
    hashes={k:sha(Path(k).read_bytes()) for k in SOURCES}
    reviewed=all(hashes[k]==v for k,v in SOURCES.items())
    if spec['variant']==PILOT:
        reviewed=reviewed and script=='night_generalist_ref'
    else:
        reviewed=reviewed and script in NATIVE and all(
            sha(Path(k).read_bytes())==v for k,v in NATIVE.get(script,{}).items())
    return dict(folder=str(folder),variant=spec['variant'],scene=spec['scene'],steps=len(sent),
         rate=spec['rate'],prefix=spec['prefix'],score=len(hits),events=hits,complete=summary['complete'],
         source_reviewed=reviewed,ledger=ledger,outcome=details)


def run(tag):
    require(tag.startswith('night-generalist') and Path(tag).name==tag,'unexpected lane')
    d=BASE/tag
    jid=(d/'job.id').read_text().strip()
    require(jid.isdigit(),'job identity')
    plan=read(d/'plan.json')
    dispatch=read(d/'dispatch.json')
    script=dispatch['script']
    require(sha((d/'plan.json').read_bytes())==dispatch['plan_hash'],'plan drift')
    require(sha(Path('iteration',script+'.py').read_bytes())==dispatch['entry_hash'],'entry point drift')
    out=dict(job=jid,lane=tag,rows=[],pending=[],failed={},script=script,entry_hash=dispatch['entry_hash'])
    for index,spec in enumerate(plan):
        trial=d/jid/str(index)
        if not (trial/'summary.json').is_file():
            out['pending'].append(index)
            continue
        try:
            row=review(trial,spec,script)
            row['index']=index
            out['rows'].append(row)
            print(jid,index,spec['scene'],row['score'],row['outcome']['first_close'],
                row['outcome']['premature'],'source reviewed',row['source_reviewed'],flush=True)
        except Exception as exc:
            out['failed'][str(index)]=type(exc).__name__+' '+str(exc)
    print('Awaiting',out['pending'],'excluded',out['failed'])
    rows=out['rows']
    out['qualified_full']=[r['index'] for r in rows if r['complete'] and r['source_reviewed']]
    out['stable_without_early_close']=[r['index'] for r in rows if r['source_reviewed'] and
                                       LID in r['events'] and not r['outcome']['premature']]
    out['reset_pairs']=[dict(indices=[a['index'],b['index']],scene=a['scene'],
         same_robot=a['ledger']['reset_robot_sha256']==b['ledger']['reset_robot_sha256'],
         raw_camera_equal=[u==v for u,v in zip(a['ledger']['first_rgb'],b['ledger']['first_rgb'])])
            for i,a in enumerate(rows) for b in rows[i+1:] if a['scene']==b['scene']]
    out['limits']='Raw image hashes indicate repeats only. Verify the runtime source independently. A recorded flow tensor cannot prove that the policy used only permitted inputs.'
    write(tag+'-'+jid+'.json',out)
    return out


def check():
    # Synthetic data exercise only the accounting harness, never a simulator.
    rng=np.random.default_rng(6253)
    count=0
    for rate in (30,50):
        spec=dict(variant='probe',rate=rate,prefix=4)
        t=np.arange(128)
        mapping=np.c_[t*rate//200,(t*rate//50)%4]
        q=np.flatnonzero(np.r_[True,np.diff(mapping[:,0])!=0])
        orig=rng.standard_normal((len(q),16,20)).astype(np.float32)
        code=encode(torch.from_numpy(orig))
        chunks=decode(code).numpy()
        sent=chunks[mapping[:,0],mapping[:,1]]
        prior=accepted(torch.from_numpy(sent)).numpy()
        applied=sent.copy()
        applied[:,:16]=prior[:,:16]
        hashes=np.array([[sha((str(i)+'-'+str(k)).encode()) for k in range(3)] for i in q])
        trace=dict(mapping=mapping,cmd=sent.copy(),chunks=chunks,frames=hashes)
        obs={k:np.zeros((len(q),*dim),np.float32) for k,dim in
                 [('q',(77,)),('p',(2,3)),('r',(2,4)),('g',(2,)),('prev',(19,))]}
        obs.update(tick=q)
        obs['prev'][1:]=prior[q[1:]-1]
        action_ledger(spec,trace,obs,code.numpy(),sent,applied)
        for data,index in [(trace['cmd'],(2,14)),(trace['mapping'],(1,0)),(trace['chunks'],(2,14,14)),
                           (obs['prev'],(0,12)),(obs['prev'],(5,14)),(code.numpy(),(3,0,22)),
                           (applied,(4,18)),(sent,(1,5)),(obs['tick'],(3,))]:
            old=data[index].copy()
            data[index]+=1
            try:action_ledger(spec,trace,obs,code.numpy(),sent,applied)
            except ValueError:count+=1
            else:raise AssertionError('fault accepted')
            finally:data[index]=old
        action_ledger(spec,trace,obs,code.numpy(),sent,applied)
        if rate==50:
            x=memory(obs)
            context_check(obs,x)
            for part in [0,97,98,489]:
                x[11,part]+=1
                try:context_check(obs,x)
                except ValueError:count+=1
                else:raise AssertionError('bad context accepted')
                x=memory(obs)
    require(count==22,'fault count')
    print('Validated two complete synthetic ledgers and rejected all 22 injected faults.')


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['--check']:
        check()
    else:
        for name in (sys.argv[1:] or ['night-generalist-ref']):
            run(name)


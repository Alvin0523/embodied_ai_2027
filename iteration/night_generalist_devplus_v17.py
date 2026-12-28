"""Matched forward-only evaluation of the world/local V17 branches from job 96155.

Only current and earlier public measurements enter the model. Labels and teacher
events remain on the CPU and are used for comparisons after prediction.
"""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time
import numpy as np
import torch

from generalist_demo_feedback import previous_for_queries, OBSERVED
from generalist_demo_devplus import (ROOT,ADDITIONS,TOTAL,COUNTS,blocks,read,require,
    save,sha,signature,checked,cached,digest,source)
from night_generalist_devplus import pack,measures,GENERALIST
from generalist_data import LAGS
from generalist_odopublic_codec import sequence,reading,history
from night_start import allowed

PUBLIC=Path('out/recheck/generalist-render/public-dev-v17')
EVAL=PUBLIC/'evaluation-only'
DEV_SHA='852ebdc2b8f317a6337fd5ee6ffa3323197dde3bae856629d8dda2bdd49ff40c'
FIT=Path('out/recheck/night-generalist-public')
FIT_SHA='f454bb0917498ecf10aa09f235153daf0c37b6649dba6efa8a2fd4f6673ba004'
STATS=Path('out/recheck/generalist-render/public-v18/stats.pt')
FIELDS=frozenset(OBSERVED+('odometry','has_odo'))

def extra_pins():
    paths=[Path('iteration',k+'.py')for k in (
        'generalist_public','generalist_odopublic_codec','generalist_demo_devplus',
        'generalist_demo_feedback','night_generalist_devplus','generalist_data',
        'generalist_pose_codec','generalist_spatial_codec','generalist_dense',
        'generalist_demo_labels','generalist_demo_segments','generalist_trajectory_codec',
        'generalist_edges','generalist_approach','geometry')]
    paths.extend((EVAL/'index.json',FIT/'plan.json',FIT/'dispatch.json',FIT/'job.id',
                  ROOT/'feedback.json',STATS))
    return {str(p):sha(p) for p in paths}

def frozen_inputs():
    require(sha(EVAL/'index.json')==DEV_SHA and sha(FIT/'plan.json')==FIT_SHA,'Unpinned dev or training plan')
    receipt=read(FIT/'dispatch.json')
    require(receipt['script']=='night_generalist_public_fit' and receipt['plan_hash']==FIT_SHA and
            (FIT/'job.id').read_text().strip()=='96155','Unexpected training source')
    plans=read(FIT/'plan.json')
    meta=read(EVAL/'index.json')
    require(meta['split']=='dev' and meta['evaluation_only'] is True and meta['episodes']==49 and
            meta['queries']==TOTAL and meta['version']==17 and tuple(meta['lags'])==LAGS,'Wrong dev cache')
    pins=extra_pins()
    require(pins['iteration/generalist_odopublic_codec.py']==meta['codec'],'Public encoder changed')
    for p in plans:
        require(p['sensor_windows']==p['windows']==366173 and p['frame']=='base' and
                p['schema']=='base-local6' and not p['prior_pos'] and not p['prior_rot'] and
                p['warp'] and p['use_prior'] and type(p['use_world']) is bool,'Unexpected V17 model')
        for f in ('iteration/generalist_public.py','iteration/generalist_odopublic_codec.py',str(STATS)):
            require(p['files'][f]==pins[f],'Model dependency mismatch '+f)
    stats=cached(STATS)
    require(stats['n']==366173 and stats['mean'].shape==stats['std'].shape==(50,) and
            torch.isfinite(stats['mean']).all() and (stats['std']>0).all(),'Invalid training normalization')
    return plans,meta,pins,stats

def paired_queries(meta):
    groups,q=blocks(complete=True,rehash=True)
    ids={int(k)for k in q['episode']}
    records={r['episode']:r for r in meta['records']}
    require(ids==set(records) and len(ids)==len(meta['records'])==49 and 67 not in ids and 541 in ids,
            'V17 development-only membership')
    prior,trace=previous_for_queries(groups,q)
    trace['signature']=signature(q)
    require(read(ROOT/'feedback.json')==trace,'Changed causal previous-action cache')
    features=torch.empty((TOTAL,50),dtype=torch.float32)
    valid=torch.zeros(TOTAL,dtype=torch.bool)
    contexts=[];targets=[]
    # Re-establish *actual model order* by episode and tick, never by file order.
    for b in groups:
        _,d=checked(b)
        contexts.append(d['context']);targets.append(d['target'])
    x=torch.cat(contexts)
    require(torch.equal(x[:,95:98],prior[:,16:19]),'Body command feedback mismatch')
    for b in groups[:49]:
        i=b['ep'];r=records[i]
        require(i!=67 and r['split']=='dev' and r['action_hash']==b['row']['action_hash'],'Episode/split mismatch')
        file=f'{i:03}.pt'
        for path,k in ((EVAL/file,'sha256'),(PUBLIC/'observations'/file,'sensors_sha256')):
            require(sha(path)==r[k],'Dev source fingerprint '+str(i))
        z=cached(EVAL/file);raw=cached(PUBLIC/'observations'/file)
        for k in ('episode','split','action_hash'):
            require(raw[k]==z[k]==r[k],'V17 correspondence '+k)
        idx=torch.from_numpy(np.flatnonzero(q['episode']==i))
        t=torch.from_numpy(q['ix'][idx.numpy()])
        order=torch.searchsorted(z['ix'],t)
        require(len(idx)==r['starts']==len(z['ix']) and order.unique().numel()==len(order) and
                torch.equal(t,z['ix'][order]) and not valid[idx].any(),'Unmatched canonical dev starts')
        signals=[raw[k] for k in ('joint_pos','eef_pos','eef_quat')]
        joints,p,rot=signals
        require(torch.equal(x[idx,18:95],joints[t]) and len(joints)==r['frames'],'Sensor row mismatch')
        measured,_,_,_=sequence(*signals,t)
        # Independent implementation of the live prefix=4 history, also valid
        # for off-grid origins in the development edge cohort.
        readings=reading(*signals)
        causal=history(torch.stack([readings[(t-lag).clamp_min(0)] for lag in (0,)+LAGS],1))
        require(torch.equal(causal,measured) and torch.equal(z['features'][order],measured) and
                torch.equal(measured[:,4:10],p[t].flatten(1)),'Public feature mismatch '+str(i))
        if i==541:
            require(len(t)==226 and set(q['kind'][idx.numpy()].tolist())=={0,1,2} and
                    (t==0).sum()==1 and not measured[t==0,10:].any(),'Missing independent 541 reset')
        features[idx]=measured
        valid[idx]=True
    require(valid.all() and features.isfinite().all() and x.shape==(TOTAL,490),'Incomplete public dev batch')
    require(digest(features.numpy().tobytes())=='51376cd8a94cdbf65e079bbd101b341130d77ede5a0ac7a9a4f58fc9c75902e4',
            'V17 feature order changed from the verified 11,495-window cohort')
    return groups,q,prior,features,valid,trace,x,torch.cat(targets)

@torch.inference_mode()
def predict(model,inputs,alive=lambda:True):
    require(set(inputs)==FIELDS,'Non-observation model input')
    require(all(len(t)==len(inputs['state']) for t in inputs.values()),'Unequal input lengths')
    require(inputs['has_odo'].dtype==torch.bool and inputs['has_odo'].all() and
            inputs['odometry'].shape==(len(inputs['state']),50),'Missing public measurements')
    out=[]
    for j in range(0,len(inputs['state']),32):
        if j%1024==0:require(alive(),'Stopped')
        batch={k:v[j:j+32] for k,v in inputs.items()}
        y=model.predict(batch)
        require(y.shape==(len(batch['state']),16,24),'Bad action code')
        out.append(y.float())
    p=torch.cat(out).cpu()
    require(torch.isfinite(p).all(),'Nonfinite action code')
    return p.numpy()

def preflight():
    from generalist_public import Expert
    from generalist_spatial_codec import encode,absolute
    plans,meta,pins,stats=frozen_inputs()
    groups,q,prior,features,valid,trace,x,target=paired_queries(meta)
    rel=encode(target,x,prior,False,False,False)
    recovered=absolute(rel,x,prior,False,False,False)
    require(torch.allclose(target,recovered,atol=4.e-6,rtol=2.e-6),'V17 frame round trip failed')
    # Exercise the actual Expert.embed public branch on CPU. Replace only the
    # native learned layers with shape probes, never report model performance.
    norm=(features-stats['mean'])/stats['std']
    require(torch.isfinite(norm).all() and norm.abs().sum()>0,'Collapsed public branch')
    mask_stats=dict(hm=torch.zeros(490),hs=torch.ones(490),pm=torch.zeros(20),ps=torch.ones(20),
                    om=stats['mean'],os=stats['std'])
    marker=torch.zeros(TOTAL,1)
    def probe(d,vl,image):return d[:,:1,None]*0,d[:,-50:]
    fake=SimpleNamespace(stats=mask_stats,cue=probe,h=SimpleNamespace(state_encoder=lambda x,e:x[:,:,:1]))
    args=dict(context=x,feedback=prior,odometry=features,has_odo=valid,state=torch.zeros(TOTAL,132),
              vl=marker,image=marker,att=marker)
    for active in (False,True):
        fake.spec=next(p for p in plans if p['use_world']==active)
        hidden,z=Expert.embed(fake,args,torch.zeros(TOTAL,dtype=torch.long))
        require(hidden.shape==(TOTAL,1,1),'Probe must keep one hidden row per query')
        require(torch.equal(z,norm if active else torch.zeros_like(norm)),'world/local mask divergence')
    class Fixture:
        def predict(self,d):
            require(set(d)==FIELDS,'Input leakage')
            return d['odometry'][:,None,:24].expand(-1,16,24)
    require(np.array_equal(predict(Fixture(),args)[:,0],features[:,:24].numpy()),'Prediction batch order')
    try:predict(Fixture(),dict(args,target=target))
    except ValueError:pass
    else:raise AssertionError('Accepted labels as model input')
    try:predict(Fixture(),dict(args,has_odo=torch.zeros_like(valid)))
    except ValueError:pass
    else:raise AssertionError('Accepted missing development observations')
    print('V17 CPU PASS',dict(episodes=len(set(q['episode'])),windows=TOTAL,counts=COUNTS,
          episode67=int((q['episode']==67).sum()),episode541=int((q['episode']==541).sum()),
          exact_odo=bool(valid.all()),feedback_sha256=trace['feedback_sha256'],
          feature_sha256=digest(features.numpy().tobytes()),signature=signature(q),
          max_roundtrip=float((target-recovered).abs().max()),pins=len(pins)),flush=True)

def run(spec,dest,root):
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    def alive():return all(allowed(folder) for folder in (root,GENERALIST,PUBLIC,*(m.ROOT for m in ADDITIONS)))
    require(__debug__ and alive(),'Experiment stopped')
    plans,meta,pins,stats=frozen_inputs()
    path=Path(spec['checkpoint'])
    require(sha(path)==spec['sha256'] and spec['files'] and 'reuse' not in spec,'Unverified checkpoint')
    require(all(spec['files'].get(k)==v for k,v in pins.items()),'Missing V17 extra_pins()')
    for f,v in spec['files'].items():require(sha(Path(f))==v,'Changed dependency '+f)
    state=torch.load(path,weights_only=True,map_location='cpu')
    s=state['spec'];info=state['info']
    require(s in plans and path.resolve()==(FIT/'96155'/str(plans.index(s))/'epoch-1-shard-12.pt').resolve()
            and info['study']=='fit' and info['episodes']==802 and info['epochs_completed']==1
            and info['public_sensor_queries']==info['windows']==366173 and info['draw']==s['expected_draw']
            and info['name']==s['name']==spec['name'] and 'positions' in state,'Expected completed 96155 V17 checkpoint')
    require(torch.equal(state['stats']['om'],stats['mean']) and torch.equal(state['stats']['os'],stats['std']),
            'Checkpoint lost public training normalization')
    groups,q,prior,odo,available,metadata,x,codes=paired_queries(meta)
    require(alive(),'Stopped')
    inputs,target=pack(groups,0,'cuda')
    inputs.update(feedback=prior.cuda(),odometry=odo.cuda(),has_odo=available.cuda())
    require(torch.equal(x,inputs['context'].cpu()) and np.array_equal(target,codes.numpy()),'Packed row drift')
    print('verified development V17 inputs',COUNTS,'observations',tuple(inputs),flush=True)
    from generalist_public import Expert
    model=Expert(s,weights=state)
    del state
    require(not model.cue.training and not model.h.training,'Training mode')
    y=predict(model,inputs,alive)
    # Store the hidden predictions separately for posthoc comparisons.
    # This evaluation branch has no action or physical state labels.
    forecast=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start_row in range(0,TOTAL,48):
            if start_row%960==0:require(alive(),'Stopped')
            b={k:t[start_row:start_row+48] for k,t in inputs.items()}
            emb=torch.full((len(b['vl']),),10,device='cuda',dtype=torch.long)
            _,(future,base,world)=model.embed(b,emb)
            ss=model.stats
            fields=[future.float()*ss['fs']+ss['fm'],base.float()*ss['se2_std']+ss['se2_mean'],world.float()*ss['interactive_std']+ss['interactive_mean']]
            forecast.append([x.cpu() for x in fields])
    output={k:torch.cat(x)for k,x in zip(('future','se2','interaction'),zip(*forecast),strict=True)}
    require(all(len(t)==TOTAL and torch.isfinite(t).all()for t in output.values()),'Nonfinite forecast')
    del inputs
    require(y.shape==target.shape and alive(),'Incomplete predictions')
    dest.mkdir(parents=True)
    tmp=dest/'forecast.partial.npz'
    np.savez(tmp,**output)
    tmp.replace(dest/'forecast.npz')
    p=dest/'predictions.npz'
    tmp=dest/'predictions.partial.npz'
    np.savez(tmp,**q,code=y,target=target)
    tmp.replace(p)
    result=dict(study='devplus',forecast_sha256=sha(dest/'forecast.npz'),name=spec['name'],version='v17',use_world=s['use_world'],public_sha256=DEV_SHA,public_windows=TOTAL,public_features_sha256=digest(odo.numpy().tobytes()),allow_tf32=torch.backends.cuda.matmul.allow_tf32,episodes=49,**measures(y,target),
             checkpoint_sha256=spec['sha256'],predictions_sha256=sha(p),feedback_sha256=metadata['feedback_sha256'],
             cohorts={label:measures(y[q['kind']==k],target[q['kind']==k])
                   for k,label in enumerate(('original','edges','approach'))},
             reused=0,forwarded=TOTAL,signature=signature(q),elapsed_s=time.monotonic()-start,
             peak_gb=torch.cuda.max_memory_allocated()/1.e9)
    save(dest/'summary.json',result)
    print('PASS',result,flush=True)


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    if sys.argv[1:]==['--check']:return preflight()
    require(len(sys.argv)==1,'Only --check or scheduled worker mode')
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    index=os.environ['SLURM_ARRAY_TASK_ID']
    run(read(root/'plan.json')[int(index)],root/os.environ['SLURM_ARRAY_JOB_ID']/index,root)


if __name__=='__main__':
    main()

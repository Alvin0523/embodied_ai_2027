"""Forward-only V19, V20 and V21 comparison on the locked V17 devplus cohort.

--check [FINAL.pt ...]   CPU verification, no predictions or scheduling.
--plan FINAL.pt ...      Print an evaluation plan on stdout, never submit.
No arguments             One scheduled worker, one finished fit, no prediction reuse.
"""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

import night_generalist_devplus_v17 as base
from night_generalist_devplus_v17 import require,read,sha,save,digest,TOTAL,COUNTS
from night_start import allowed

HOME=Path('out/recheck')
ROUTE=HOME/'night-generalist-route'
ROUTE_PLAN='052b20f4c0f08427f1460e88bf0c258bf635830dd02142ecfc0f6d54ff12b0b8'
V17_ENTRY='31b6cba249e9b110ec4e340d81adbdf280814f4aafc34119f11ddae47de21296'
FINAL='epoch-1-shard-12.pt'
MODEL_FILES=('generalist_data','generalist_codec','generalist_model','generalist_pose',
             'generalist_trajectory','generalist_body','generalist_pose_codec',
             'generalist_trajectory_codec','generalist_odopublic_codec','generalist_spatial_codec',
             'geometry','ground_data','ground_native','joint_features','joint_model')

def canonical(path):
    return Path(path).resolve(strict=True).relative_to(Path.cwd().resolve())

def frozen():
    require(__debug__ and sha(Path(base.__file__))==V17_ENTRY,'V17 evaluator changed')
    _,meta,pins,stats=base.frozen_inputs()
    for f in ('night_generalist_devplus_v17','night_generalist_devplus_v19','night_start',
              'generalist_route',*MODEL_FILES):
        path=Path('iteration',f+'.py')
        pins[str(path)]=sha(path)
    path=Path('iteration/kinematics.json')
    pins[str(path)]=sha(path)
    return meta,pins,stats

def fit_receipt(path,pins):
    require(path.name==FINAL and path.parent.name.isdecimal() and path.parents[1].name.isdecimal(),
            'Only final training checkpoints, never prevalidation, partial or selected rollouts')
    root=path.parents[2]
    require(root.parent==HOME and (root==ROUTE or root.name.startswith('night-generalist-alignment-')),
            'Unexpected fit root')
    for file in (root/'plan.json',root/'dispatch.json',root/'job.id',path.parent/'summary.json',path.with_suffix('.json')):
        pins[str(file)]=sha(file)
    job=(root/'job.id').read_text().strip()
    plan=read(root/'plan.json')
    receipt=read(root/'dispatch.json')
    entry='night_generalist_route_fit' if root==ROUTE else 'night_generalist_alignment_fit'
    require(receipt['script']==entry and receipt['size']==len(plan) and
            receipt['plan_hash']==pins[str(root/'plan.json')] and
            receipt['entry_hash']==sha(Path('iteration',entry+'.py')) and
            path.parents[1].name==job and 0<=int(path.parent.name)<len(plan),'Unverified fit dispatch')
    s=plan[int(path.parent.name)]
    if root==ROUTE:
        require(job=='96178' and receipt['plan_hash']==ROUTE_PLAN,'Unexpected V19 source')
        return s,'route','v19'
    family=s['family']
    require(family in ('public','route') and root.name.startswith('night-generalist-alignment-'+family),
            'Unknown alignment family')
    warm=canonical(s['warm'])
    source=ROUTE if family=='route' else base.FIT
    source_digest=ROUTE_PLAN if family=='route' else base.FIT_SHA
    require(warm.parents[2]==source and warm.name==FINAL and
            warm.parents[1].name==('96178' if family=='route' else '96155') and
            sha(source/'plan.json')==source_digest,'Unverified alignment warm start')
    parent=read(source/'plan.json')[int(warm.parent.name)]
    for f in (warm,warm.parent/'summary.json'):
        pins[str(f)]=sha(f)
        require(pins[str(f)]==s['files'][str(f)],'Changed warm start')
    require(read(warm.parent/'summary.json')['name']==parent['name']==s['initial_name'] and
            parent['use_world'] and parent['seed']==2519 and all(
                parent.get(k)==s.get(k) for k in ('route_type','learned_prior','frame','schema','flow_steps')),
            'Alignment ancestry mismatch')
    return s,family,('v20' if family=='public' else 'v21')

def actor(family):
    if family=='public':
        import generalist_public as module
    else:
        require(family=='route','Unsupported actor')
        import generalist_route as module
    return module

def verify_model(s,state,family,pins,stats):
    require(s==state['spec'] and s['frame']=='base' and s['schema']=='base-local6' and
            s['sensor_windows']==s['windows']==366173 and s['use_world'] and s['history'] and
            not s['prior_rot'] and not s['prior_pos'] and s['warp'] and s['use_prior'] and
            s['flow_steps']==4 and 'positions' in state,'Unexpected model')
    for f in (*MODEL_FILES,'generalist_'+family):
        path=str(Path('iteration',f+'.py'))
        require(s['files'][path]==pins[path],'Fit dependency mismatch '+path)
    for path in (str(base.STATS),'iteration/kinematics.json'):
        require(s['files'][path]==pins[path],'Input dependency mismatch '+path)
    ss=state['stats']
    require(torch.equal(ss['om'],stats['mean']) and torch.equal(ss['os'],stats['std']),
            'Lost training sensor statistics')
    if family=='route':
        prior=torch.tensor(s['learned_prior'],dtype=torch.float32)
        require(s['route_type'] in ('joint','cluster','single') and
                torch.equal(ss['prior_probs'],prior) and prior.shape==(12,) and (prior>=0).all() and
                abs(prior.sum().item()-1)<1.e-5 and
                state['context']['intent_latent.weight'].shape==(256,12),'Invalid learned prior')
    else:
        require('prior_probs' not in ss and 'intent_latent.weight' not in state['context'] and
                'learned_prior' not in s,'Route data in public actor')

def load_final(path,basepins,stats):
    path=canonical(path)
    pins=basepins.copy()
    s,family,version=fit_receipt(path,pins)
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    verify_model(s,state,family,pins,stats)
    info=state['info']
    summary=read(path.parent/'summary.json')
    require(info==read(path.with_suffix('.json')) and all(summary[k]==v for k,v in info.items()) and
            Path(summary['checkpoints'][-1]).stem==path.stem and info['study']=='fit' and
            info['name']==s['name'] and info['episodes']==802 and info['epochs_completed']==1 and
            info['shards_done']==info['shards'] and info['draw']==s['expected_draw'] and
            info['examples']==s['examples'] and info['dev_is_missing_sensors'] is True,
            'Fit incomplete or metadata changed')
    if version=='v19':
        require(info['public_sensor_queries']==info['windows']==366173 and
                info['shards_done']==12 and info['switches']==s['switches'],'Incomplete V19 training')
    else:
        require(info['source_windows']==366173 and info['windows']==s['subset_windows'] and
                info['observer_windows']==s['subset_measured'] and info['step']==s['steps'] and
                info['paired_examples']==8*s['steps'] and info['original_examples']==24*s['steps'] and
                info['pair_sha256']==s['pair_hash'] and info['keep_draw']==s['expected_keep'] and
                info['sensor_only_perturbed'] is s['perturbed'] and info['warm']==s['warm'],
                'Unverified paired alignment training')
    row=dict(checkpoint=str(path),sha256=sha(path),name=s['name'],version=version,family=family,files=pins)
    return row,state

def plan(paths):
    require(len(paths)>0,'--plan needs at least one final checkpoint')
    _,pins,stats=frozen()
    rows=[load_final(p,pins,stats)[0] for p in paths]
    require(len({r['name']for r in rows})==len(rows),'Duplicate model names')
    return rows

@torch.inference_mode()
def probe(family,state,groups,x,prior,odo,has_odo):
    # CPU compatibility check of the actual sensor+image context and learned
    # prior. Native GR00T's state encoder and action predictions need the GPU.
    mod=actor(family)
    cue=mod.SpatialContext().eval()
    cue.load_state_dict(state['context'],strict=True)
    stub=SimpleNamespace(stats=state['stats'],spec=state['spec'],cue=cue,
            h=SimpleNamespace(state_encoder=lambda st,emb:torch.zeros(len(st),1,1536)))
    for j in (0,49,len(groups)-1):
        v,d=base.checked(groups[j])
        ix=sum(len(b['ix']) for b in groups[:j])
        sl=slice(ix,ix+min(4,len(d['context'])))
        data={k:v[k][:sl.stop-sl.start] for k in ('vl','image','att','state')}
        data.update(context=x[sl],feedback=prior[sl],odometry=odo[sl],has_odo=has_odo[sl])
        require(set(data)==base.FIELDS and torch.equal(data['context'],d['context'][:len(data['vl'])]),
                'Unexpected probe inputs')
        n=len(data['vl'])
        vec=torch.full((n,),10,dtype=torch.long)
        hidden,forecast=mod.Expert.embed(stub,data,vec)
        require(hidden.shape==(n,1,1536) and tuple(v.shape[1:] for v in forecast)==((3,11),(3,),(3,30))
                and all(t.isfinite().all()for t in (hidden,*forecast)),'Invalid forecast')
        if family=='route':
            # Prove accidental per-episode routing would not change this eval
            # branch, and separately ensure our worker rejects such inputs.
            alt=(state['stats']['prior_probs'].argmax().item()+1)%12
            injected=dict(data,route=torch.full((n,),alt))
            altered,_=mod.Expert.embed(stub,injected,vec)
            require(torch.equal(hidden,altered),'Evaluation used per-episode labels')
            try:base.predict(None,injected)
            except ValueError:pass
            else:raise AssertionError('Accepted route in evaluator')
        try:base.predict(None,dict(data,target=d['target'][:n]))
        except ValueError:pass
        else:raise AssertionError('Accepted targets in evaluator')
    print('CPU context passed',state['spec']['name'],family,flush=True)

def preflight(paths):
    meta,pins,stats=frozen()
    work=[]
    for path in paths:
        row,state=load_final(path,pins,stats)
        work.append((row['family'],state))
        print('Verified final',row['version'],row['name'],flush=True)
    if not paths:
        # Existing parent models are sufficient to smoke-test both deployment
        # classes before the new final alignment checkpoints are available.
        for family,root,job in [('public',base.FIT,'96155'),('route',ROUTE,'96178')]:
            folder=root/job/'0'
            path=folder/FINAL
            if not (folder/'summary.json').exists():path=folder/'epoch-1-shard-6.pt'
            state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            require(sha(root/'plan.json')==(ROUTE_PLAN if family=='route' else base.FIT_SHA),
                    'Changed base plan')
            verify_model(read(root/'plan.json')[0],state,family,pins,stats)
            work.append((family,state))
            print('Shape check only',path,flush=True)
    groups,q,prior,odo,mask,trace,x,target=base.paired_queries(meta)
    require(len(x)==TOTAL and mask.all() and len(target)==TOTAL and trace['signature']==base.signature(q),
            'Lost exact V17 correspondence')
    for family,state in work:probe(family,state,groups,x,prior,odo,mask)
    print('CPU PASS',TOTAL,COUNTS,base.signature(q),digest(odo.numpy().tobytes()),flush=True)

@torch.inference_mode()
def forecast(model,inputs,alive):
    batches=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,TOTAL,48):
            if j%960==0:require(alive(),'Stopped')
            batch={k:t[j:j+48] for k,t in inputs.items()}
            emb=torch.full((len(batch['vl']),),10,device='cuda',dtype=torch.long)
            _,(future,pose,world)=model.embed(batch,emb)
            s=model.stats
            batches.append([a.cpu()for a in (future.float()*s['fs']+s['fm'],pose.float()*s['se2_std']+s['se2_mean'],
                   world.float()*s['interactive_std']+s['interactive_mean'])])
    result={k:torch.cat(x)for k,x in zip(('future','se2','interaction'),zip(*batches),strict=True)}
    require(all(len(t)==TOTAL and torch.isfinite(t).all() for t in result.values()),'Nonfinite forecast')
    return result

def run(spec,dest,root):
    start=time.monotonic()
    def alive():return all(allowed(folder) for folder in (root,base.GENERALIST,base.PUBLIC,*(m.ROOT for m in base.ADDITIONS)))
    require(alive() and not dest.exists(),'Stopped or output exists')
    meta,pins,stats=frozen()
    row,state=load_final(spec['checkpoint'],pins,stats)
    require(spec==row,'Unpinned or altered devplus evaluation plan')
    groups,q,prior,odo,mask,trace,x,target=base.paired_queries(meta)
    require(alive(),'Stopped')
    inputs,reference=base.pack(groups,0,'cuda')
    inputs.update(feedback=prior.cuda(),odometry=odo.cuda(),has_odo=mask.cuda())
    require(set(inputs)==base.FIELDS and torch.equal(inputs['context'].cpu(),x) and
            np.array_equal(reference,target.numpy()),'Packed observation or target drift')
    print('Verified V17 cohort',COUNTS,tuple(inputs),spec['name'],flush=True)
    s=state['spec']
    model=actor(spec['family']).Expert(s,weights=state)
    del state
    require(not model.cue.training and not model.h.training,'Training mode')
    y=base.predict(model,inputs,alive)
    future=forecast(model,inputs,alive)
    require(y.shape==reference.shape and alive(),'Incomplete predictions')
    dest.mkdir(parents=True)
    for name,arrays in (('forecast',future),('predictions',dict(**q,code=y,target=reference))):
        tmp=dest/(name+'.partial.npz')
        np.savez(tmp,**arrays)
        tmp.replace(dest/(name+'.npz'))
    summary=dict(study='devplus',name=spec['name'],version=spec['version'],family=spec['family'],
        use_world=s['use_world'],route_type=s.get('route_type'),perturbed=s.get('perturbed'),
        public_sha256=base.DEV_SHA,public_windows=TOTAL,public_features_sha256=digest(odo.numpy().tobytes()),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,episodes=49,**base.measures(y,reference),
        checkpoint_sha256=spec['sha256'],forecast_sha256=sha(dest/'forecast.npz'),
        predictions_sha256=sha(dest/'predictions.npz'),feedback_sha256=trace['feedback_sha256'],
        cohorts={label:base.measures(y[q['kind']==k],reference[q['kind']==k])
                  for k,label in enumerate(('original','edges','approach'))},
        reused=0,forwarded=TOTAL,signature=base.signature(q),elapsed_s=time.monotonic()-start,
        peak_gb=torch.cuda.max_memory_allocated()/1.e9)
    save(dest/'summary.json',summary)
    print('PASS',summary,flush=True)

def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    if sys.argv[1:2]==['--check']:return preflight(sys.argv[2:])
    if sys.argv[1:2]==['--plan']:
        print(json.dumps(plan(sys.argv[2:]),indent=2,allow_nan=False))
        return
    require(len(sys.argv)==1,'Expected --check, --plan or no worker arguments')
    root=HOME/os.environ['ECM_EXPERIMENT']
    index=os.environ['SLURM_ARRAY_TASK_ID']
    run(read(root/'plan.json')[int(index)],root/os.environ['SLURM_ARRAY_JOB_ID']/index,root)

if __name__=='__main__':main()

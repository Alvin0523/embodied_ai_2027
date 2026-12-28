"""V7-only forward inference using strictly causal measured feedback."""
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch

from generalist_demo_feedback import previous_for_queries,predict
from generalist_demo_devplus import (ROOT,ADDITIONS,TOTAL,COUNTS,blocks,read,require,save,sha,signature)
from night_generalist_devplus import pack,measures,GENERALIST
from night_start import allowed


def preflight():
    groups,q=blocks(complete=True,rehash=True)
    prior,record=previous_for_queries(groups,q)
    from generalist_pose_codec import encode,absolute,features,rot
    from generalist_spatial_codec import encode as fixed_encode,absolute as fixed_absolute
    from generalist_dense import cached
    x,y=[],[]
    for b in groups:
        d=cached(b['labels'])
        x.append(d['context'])
        y.append(d['target'])
    x=torch.cat(x)
    y=torch.cat(y)
    require(torch.equal(x[:,95:98],prior[:,16:19]),'V7 paired body feedback')
    p=features(x,prior)
    require(p.shape==(TOTAL,20) and torch.isfinite(p).all(),'V7 prior pose features')
    record['signature']=signature(q)
    require(read(ROOT/'feedback.json')==record,'Feedback differs from V3')
    errors=[]
    for pos in (True,False):
        angle=pos
        for frame in ('base','wrist','increments'):
            if frame=='increments':
                rel=encode(y,x,prior,pos,angle)
                z=absolute(rel,x,prior,pos,angle)
            else:
                rel=fixed_encode(y,x,prior,pos,angle,frame=='wrist')
                z=fixed_absolute(rel,x,prior,pos,angle,frame=='wrist')
            d=(z-y).abs()
            err=dict(frame=frame,prior_pos=pos,prior_rot=angle,xyz=float(d[:,:,:6].max()),rotation=float(d[:,:,6:18].max()),
                     body=float(d[:,:,18:21].max()),sign=float(d[:,:,21:23].max()),residual=float(d[:,:,23].max()))
            r=rot(z[:,:,6:18])
            ortho=(r.transpose(-1,-2)@r-torch.eye(3)).abs().max()
            err['max_orthogonal_error']=float(ortho)
            print('V7 reference roundtrip',err,flush=True)
            require(torch.allclose(y,z,atol=4.e-6,rtol=2.e-6) and err['sign']==err['residual']==0
                    and ortho<4.e-6,'V7 pose reference roundtrip')
            errors.append(err)
    save(ROOT/'pose-codec-v7.json',dict(signature=record['signature'],feedback_sha256=record['feedback_sha256'],
        windows=len(x),horizon=16,checks=errors))
    print('V7 CPU reference validation passed',TOTAL,flush=True)


def run(spec,dest,root):
    # Preserve full-precision pose composition in the same way as the fit
    # and live evaluator. Native learned layers retain their own autocast.
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    def alive():return all(allowed(folder) for folder in (root,GENERALIST,*(m.ROOT for m in ADDITIONS)))
    require(__debug__ and alive(),'Experiment stopped')
    path=Path(spec['checkpoint'])
    require(sha(path)==spec['sha256'] and spec['files'] and 'reuse' not in spec,'Unverified checkpoint')
    for f,v in spec['files'].items():require(sha(Path(f))==v,'Changed dependency '+f)
    state=torch.load(path,weights_only=True,map_location='cpu')
    s=state['spec']
    require(state['info']['study']=='fit' and state['info']['episodes']==802 and
            state['info']['name']==s['name']==spec['name'] and s['schema']==s['frame']+'-local6' and
            s['use_prior'] and s['warp'] and 'positions' in state and 'agreement' in s and s['windows']==366173,'Expected V7 checkpoint')
    groups,q=blocks(complete=True,rehash=True)
    prior,metadata=previous_for_queries(groups,q)
    metadata['signature']=signature(q)
    require(read(ROOT/'feedback.json')==metadata,'Feedback differs from CPU preflight')
    require(alive(),'Stopped')
    inputs,target=pack(groups,0,'cuda')
    inputs['feedback']=prior.cuda()
    require(torch.equal(inputs['context'][:,95:98],inputs['feedback'][:,16:19]),'Packed feedback mismatch')
    print('verified development V7 inputs',COUNTS,'observations',tuple(inputs),flush=True)
    from generalist_transport import Expert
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
            _,(future,base,world,long,identity)=model.embed(b,emb)
            ss=model.stats
            fields=[future.float()*ss['fs']+ss['fm'],base.float()*ss['se2_std']+ss['se2_mean'],world.float()*ss['interactive_std']+ss['interactive_mean'],long.float()*ss['long_std']+ss['long_mean'],identity.float().softmax(1)]
            forecast.append([x.cpu() for x in fields])
    output={k:torch.cat(x)for k,x in zip(('future','se2','interaction','long','identity'),zip(*forecast),strict=True)}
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
    result=dict(study='devplus',forecast_sha256=sha(dest/'forecast.npz'),name=spec['name'],version='v7',allow_tf32=torch.backends.cuda.matmul.allow_tf32,episodes=49,**measures(y,target),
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

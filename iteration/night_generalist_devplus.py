"""Forward-only development pass for one unmodified GR00T expert.

The optional original-cohort reuse requires identical checkpoint and source
provenance. Only observations are passed to the inference function.
"""
from pathlib import Path
import argparse
import os
import time

import numpy as np
import torch

from generalist_data import ROOT as GENERALIST
from generalist_demo_devplus import (ADDITIONS,COUNTS,INPUTS,ROOT,TOTAL,blocks,checked,
    read,reference,require,reuse,save,sha,signature)
from night_start import allowed


def family(spec):
    if 'schema' not in spec:return 'v1'
    require(spec['schema'] in ('deltaXYZ-absolute6','absolute6'),'Unknown coordinate schema')
    return 'v2'


def expert(state):
    if family(state['spec'])=='v2':
        from generalist_motion import Expert
    else:
        from generalist_model import Expert
    return Expert(state['spec'],weights=state)


def pack(groups,skip,device):
    """Copy only observations to the device. Keep targets entirely on CPU."""
    n=TOTAL-skip
    out={}
    labels=[]
    done=0
    for b in groups:
        if skip and b['kind']==0:
            from generalist_dense import cached
            labels.append(cached(b['labels'])['target'])
            continue
        v,d=checked(b)
        labels.append(d['target'])
        count=len(b['ix'])
        for k in INPUTS:
            x=(d if k=='context' else v)[k]
            if k not in out:out[k]=torch.empty((n,*x.shape[1:]),dtype=x.dtype,device=device)
            require(out[k].dtype==x.dtype,'Cache dtype mismatch')
            out[k][done:done+count].copy_(x)
        done+=count
    require(n==done and set(out)==set(INPUTS),'Incorrect input coverage')
    target=torch.cat(labels)
    require(target.shape==(TOTAL,16,24) and torch.isfinite(target).all(),'Invalid reference targets')
    return out,target.numpy()


@torch.inference_mode()
def forward(m,inputs,check=lambda:True):
    require(set(inputs)==set(INPUTS),'Refuse future, action or label inputs')
    n=len(inputs['state'])
    require(all(len(v)==n for v in inputs.values()),'Input lengths')
    pred=[]
    for j in range(0,n,32):
        if j%1024==0:require(check(),'Stopped')
        x={k:v[j:j+32] for k,v in inputs.items()}
        p=m.predict(x)
        require(p.shape==(len(x['state']),16,24),'Unexpected expert width')
        pred.append(p.float())
    y=torch.cat(pred).cpu()
    require(torch.isfinite(y).all(),'Nonfinite predictions')
    return y.numpy()


def measures(code,t):
    e=code[:,:4]-t[:,:4]
    mm=1e3*np.linalg.norm(e[:,:,:6].reshape(-1,2,3),axis=2).mean(0,dtype=float)
    return dict(windows=len(code),left_mm=float(mm[0]),right_mm=float(mm[1]),
        base_error=float(np.linalg.norm(e[:,:,18:21],axis=-1).mean()),
        grip_error=float(((code[:,:4,21:23]>0)!=(t[:,:4,21:23]>0)).mean()))


def run(spec,dest,root,make_expert=expert):
    """An alternate trained architecture may supply its own frozen expert factory."""
    start=time.monotonic()
    def live():return all(allowed(folder) for folder in (root,GENERALIST,*(m.ROOT for m in ADDITIONS)))
    require(__debug__ and live(),'Experiment disabled')
    path=Path(spec['checkpoint'])
    require(sha(path)==spec['sha256'],'Checkpoint fingerprint')
    require(spec['files'],'Missing pinned model files')
    for k,v in spec['files'].items():require(sha(Path(k))==v,'Changed model dependency '+k)
    require(('reuse' in spec)==('reuse_sha256' in spec),'Incomplete reuse request')
    groups,queries=blocks(complete=True,rehash=True)
    skip=COUNTS[0] if 'reuse' in spec else 0
    state=torch.load(path,map_location='cpu',weights_only=True)
    require(state['info']['episodes']==802 and state['info']['study']=='fit','Full training split required')
    train=state['spec']
    require(train['name']==spec['name'] and train['name']==state['info']['name'],'Wrong checkpoint name')
    if make_expert is expert:
        version=family(train)
    else:version=spec['version']
    require(live(),'Stopped')
    inputs,target=pack(groups,skip,'cuda')
    prev=None
    if skip:
        original={k:v[:skip] for k,v in dict(queries,target=target).items()}
        prev=reuse(spec,original)
    print('verified development inputs',COUNTS,'expert',version,'reuse',skip,flush=True)
    model=make_expert(state)
    del state
    require(not model.cue.training and not model.h.training,'Expert not frozen for evaluation')
    y=forward(model,inputs,live)
    if skip:y=np.concatenate((prev,y))
    del inputs
    require(y.shape==target.shape and live(),'Incomplete predictions')
    dest.mkdir(parents=True)
    path=dest/'predictions.npz'
    tmp=dest/'predictions.partial.npz'
    np.savez(tmp,**queries,code=y,target=target)
    tmp.replace(path)
    result=dict(study='devplus',name=spec['name'],version=version,episodes=49,
        **measures(y,target),checkpoint_sha256=spec['sha256'],predictions_sha256=sha(path),
        cohorts={label:measures(y[queries['kind']==k],target[queries['kind']==k])
                 for k,label in enumerate(('original','edges','approach'))},
        reused=skip,reused_source=spec.get('reuse'),forwarded=TOTAL-skip,
        signature=signature(queries),elapsed_s=time.monotonic()-start,
        peak_gb=torch.cuda.max_memory_allocated()/1.e9)
    save(dest/'summary.json',result)
    print('PASS',result,flush=True)


def preflight(complete):
    groups,q=blocks(complete=complete,rehash=True)
    data,episodes=reference(groups,q)
    require(len(episodes)==49 and len(data['ix'])==TOTAL,'Development coverage')
    require(family({})=='v1' and family({'schema':'absolute6'})=='v2' and
            family({'schema':'deltaXYZ-absolute6'})=='v2','Architecture detection')
    class Fixture:
        def predict(self,x):
            require(set(x)==set(INPUTS),'Labels leaked')
            return x['state'][:,:1,None].expand(-1,16,24)
    x={k:torch.arange(65,dtype=torch.float32)[:,None] for k in INPUTS}
    require(np.array_equal(forward(Fixture(),x)[:,1,6],np.arange(65)),'Batch order')
    try:forward(Fixture(),dict(x,target=torch.zeros(65)))
    except ValueError:pass
    else:raise AssertionError('Accepted label inputs')
    from generalist_demo_devplus_report import check
    edge=check(data)
    ready=[sum(b['kind']==i and b['ready'] for b in groups) for i in range(3)]
    result=dict(episodes=len(episodes),cohort_counts=COUNTS,ready_caches=ready,signature=signature(q),
                verified_all_caches=ready==[49,49,4],events=edge)
    save(ROOT/('verified.json' if complete else 'preflight.json'),result)
    print('CPU checks',result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.check or args.verify:
        preflight(args.verify)
        return
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    index=os.environ['SLURM_ARRAY_TASK_ID']
    spec=read(root/'plan.json')[int(index)]
    run(spec,root/os.environ['SLURM_ARRAY_JOB_ID']/index,root)


if __name__=='__main__':
    main()


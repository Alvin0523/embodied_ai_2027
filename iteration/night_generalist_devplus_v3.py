"""V3-only forward inference using strictly causal measured feedback."""
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch

from generalist_demo_feedback import previous_for_queries,predict,check_feedback,OBSERVED
from generalist_demo_devplus import (ROOT,ADDITIONS,TOTAL,COUNTS,blocks,read,require,save,sha,signature)
from night_generalist_devplus import pack,measures,GENERALIST
from night_start import allowed


def preflight():
    groups,q=blocks(complete=True,rehash=True)
    prior,record=previous_for_queries(groups,q)
    bad=prior.clone()
    bad[1,0]+=.1
    for altered in (bad,torch.roll(prior,1,0)):
        try:check_feedback(prior,altered,'corruption check')
        except ValueError:pass
        else:raise AssertionError('Accepted invalid feedback')
    class Fixture:
        def predict(self,x):
            require(set(x)==set(OBSERVED),'Unexpected fields')
            return x['feedback'][:,14:15,None].expand(-1,16,24)
    x={k:torch.zeros(TOTAL,1) for k in OBSERVED}
    x['feedback']=prior
    p=predict(Fixture(),x)
    require(np.array_equal(p[:,0,0],prior[:,14].numpy()),'Feedback order')
    for key in ['episode','ix','future','target','mask']:
        try:predict(Fixture(),dict(x,**{key:prior}))
        except ValueError:pass
        else:raise AssertionError('Accepted forbidden field '+key)
    record['signature']=signature(q)
    save(ROOT/'feedback.json',record)
    print('V3 CPU validation', {k:v for k,v in record.items() if k!='files'},flush=True)


def run(spec,dest,root):
    start=time.monotonic()
    def alive():return all(allowed(folder) for folder in (root,GENERALIST,*(m.ROOT for m in ADDITIONS)))
    require(__debug__ and alive(),'Experiment stopped')
    path=Path(spec['checkpoint'])
    require(sha(path)==spec['sha256'] and spec['files'] and 'reuse' not in spec,'Unverified checkpoint')
    for f,v in spec['files'].items():require(sha(Path(f))==v,'Changed dependency '+f)
    state=torch.load(path,weights_only=True,map_location='cpu')
    s=state['spec']
    require(state['info']['study']=='fit' and state['info']['episodes']==802 and
            state['info']['name']==s['name']==spec['name'] and s['schema'] in
            ('increments-absolute6','deltaXYZ-absolute6') and 'positions' in state,'Expected V3 checkpoint')
    groups,q=blocks(complete=True,rehash=True)
    prior,metadata=previous_for_queries(groups,q)
    metadata['signature']=signature(q)
    require(read(ROOT/'feedback.json')==metadata,'Feedback differs from CPU preflight')
    require(alive(),'Stopped')
    inputs,target=pack(groups,0,'cuda')
    inputs['feedback']=prior.cuda()
    require(torch.equal(inputs['context'][:,95:98],inputs['feedback'][:,16:19]),'Packed feedback mismatch')
    print('verified development V3 inputs',COUNTS,'observations',tuple(inputs),flush=True)
    from generalist_trajectory import Expert
    model=Expert(s,weights=state)
    del state
    require(not model.cue.training and not model.h.training,'Training mode')
    y=predict(model,inputs,alive)
    del inputs
    require(y.shape==target.shape and alive(),'Incomplete predictions')
    dest.mkdir(parents=True)
    p=dest/'predictions.npz'
    tmp=dest/'predictions.partial.npz'
    np.savez(tmp,**q,code=y,target=target)
    tmp.replace(p)
    result=dict(study='devplus',name=spec['name'],version='v3',episodes=49,**measures(y,target),
             checkpoint_sha256=spec['sha256'],predictions_sha256=sha(p),feedback_sha256=metadata['feedback_sha256'],
             cohorts={label:measures(y[q['kind']==k],target[q['kind']==k])
                   for k,label in enumerate(('original','edges','approach'))},
             reused=0,forwarded=TOTAL,signature=signature(q),elapsed_s=time.monotonic()-start,
             peak_gb=torch.cuda.max_memory_allocated()/1.e9)
    save(dest/'summary.json',result)
    print('PASS',result,flush=True)


def main():
    torch.set_num_threads(2)
    if sys.argv[1:]==['--check']:return preflight()
    require(len(sys.argv)==1,'Only --check or scheduled worker mode')
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    index=os.environ['SLURM_ARRAY_TASK_ID']
    run(read(root/'plan.json')[int(index)],root/os.environ['SLURM_ARRAY_JOB_ID']/index,root)


if __name__=='__main__':
    main()


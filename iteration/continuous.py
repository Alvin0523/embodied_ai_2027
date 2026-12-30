"""Staged GR00T experiments. Select checkpoints on dev data and gate full trials on repeatability."""
import os,sys,json,gc
from pathlib import Path
import numpy as np
import torch
from lid_specialist import rows,ck,extract,read,train_decoder,metrics,predict,task,folder
from eval_galbot import task as whole
from benchmark import run
from policy import Policy
root=Path(os.environ['RUN_ROOT'])
phase=sys.argv[1]
slot=int(sys.argv[2])
assert 0<=slot<8 and phase in ('shard','open','parts','whole')
instructions={'open':task,'parts':'Open the lid, lift the old part out of the chamber and put it in the box.','whole':whole}
def sample(a,stage):
    edges=np.flatnonzero(np.diff(a[:,15]<0))+1
    releases=[r for g,r in zip(edges[::2],edges[1::2]) if r-g>=30]
    end=min(len(a)-15,releases[1]+80) if stage=='parts' and len(releases)>1 else len(a)-15
    indices=set(range(0,end,8 if stage=='parts' else 20))
    for t in edges:
        if t<end: indices.update(range(max(0,t-16),min(end,t+17),4))
    return sorted(indices)
def shard():
    roots=[Path('pilot/data',r['path']) for r in rows]
    for stage in ['parts','whole']:
        extract(root/stage/'features',episodes=range(slot,56,8),roots=roots,
            sampler=lambda a:sample(a,stage),instruction=instructions[stage])
        gc.collect()
        torch.cuda.empty_cache()
def fit(dest):
    weights=dest/'decoder.pt'
    if weights.exists():return weights
    features=folder if phase=='open' else root/phase/'features'
    tr=read(features,range(48))
    dev=read(features,range(48,56))
    if slot&2:
        closed=(tr['y'][:,:,15]<0).any(dim=1)
        tr={k:torch.cat((v,v[closed])) for k,v in tr.items()}
    mode='relative6' if slot&1 else 'absolute6'
    model=train_decoder(tr,dev,6000,'cuda',mode=mode)
    model.update(instruction=instructions[phase],checkpoint=ck,train_episodes=list(range(48)))
    report=dict(phase=phase,mode=mode,closed_oversampling=bool(slot&2),seed=27,steps=model['steps'],
        checkpoint=ck,dev=metrics(predict(model,dev),dev['y']))
    (dest/'fit.json').write_text(json.dumps(report,indent=2))
    torch.save(model,dest/'tmp.pt')
    (dest/'tmp.pt').replace(weights)
    return weights
def evaluate():
    dest=root/phase/f'v{slot}'
    dest.mkdir(parents=True,exist_ok=True)
    weights=fit(dest)
    gc.collect()
    torch.cuda.empty_cache()
    policy=Policy(weights,'cuda')
    prefix=16 if slot&4 else 8
    def trial(label,ticks):
        path=dest/label
        if (path/'result.json').exists():return json.loads((path/'result.json').read_text())
        if path.exists():path=dest/(label+'-'+os.environ['SLURM_JOB_ID'])
        return run(policy,path,prefix,ticks,rate=50)
    previews=[trial(f'preview-{j}',1500 if phase=='open' else 3000) for j in range(5)]
    stable=sum(bool(p['points']['1b_lid_stable_open']) for p in previews)
    full=[]
    if stable>=2 or any(p['points']['2_part_lifted_1cm'] for p in previews):
        full=[trial(f'full-{j}',45000) for j in range(2)]
    (dest/'summary.json').write_text(json.dumps(dict(stable=stable,previews=previews,full=full),indent=2))
if __name__=='__main__':
    if phase=='shard':shard()
    else:evaluate()

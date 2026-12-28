"""Raw 16-demo GR00T reference with one language instruction, no task controller."""
from pathlib import Path
import os,sys,json,hashlib,random
import numpy as np
import torch
from night_start import allowed
from confirm_watch import atomic,read
from benchmark import run,schedule
from ground_data import CAMS
from eval_galbot import load,predict,ck,task
D=Path('out/recheck')/os.environ.get('ECM_EXPERIMENT','night-generalist-ref')
class Stream:
    def __init__(self,policy):
        self.policy=policy
        self.rows=[];self.chunks=[];self.images=[]
    def predict(self,obs):
        # Scene, score and task stage are never passed to the model.
        public={k:np.array(obs[k],copy=True) for k in (*CAMS,'joint_pos','actions')}
        u=self.policy(public)
        assert isinstance(u,np.ndarray) and u.shape==(16,20) and np.isfinite(u).all()
        self.rows.append([np.array(obs[k],copy=True) for k in ('joint_pos','eef_pos','eef_quat','gripper_pos','actions')])
        self.images.append([hashlib.sha256(np.ascontiguousarray(obs[k])).hexdigest() for k in CAMS])
        self.chunks.append(u.copy())
        return u

def evidence(stream,folder,spec,res):
    chunks=np.stack(stream.chunks)
    mapping=[];query=[];j=-1
    for t in range(res['steps']):
        k,refresh=schedule(t,spec['prefix'],spec['rate'])
        if refresh:j+=1;query.append(t)
        mapping.append((j,k))
    assert j+1==len(chunks) and len(query)==len(stream.images)
    ids=np.array(mapping)
    issued=chunks[ids[:,0],ids[:,1]]
    assert np.isfinite(issued).all()
    q,p,r,g,prev=[np.stack(v) for v in zip(*stream.rows)]
    np.savez(folder/'robot.npz',q=q,p=p,r=r,g=g,prev=prev,tick=query)
    np.savez(folder/'trace.npz',cmd=issued,chunks=chunks,mapping=ids,frames=stream.images)
    hits={};actual=[]
    for line in next(folder.rglob('events.jsonl')).open():
        e=json.loads(line)
        if e['type']=='action':actual.append(e['values'])
        if e['type']=='score_point':hits[e['point']]=float(e['sim_time_s'])
    err=float(np.max(np.abs(issued-np.asarray(actual))))
    assert err<1.e-5
    assert len(actual)==res['steps'] and (len(actual)==spec['steps'] or res['complete'])
    assert read(folder/'run/local-scene.json')['seed']==spec['scene']
    closed=issued[:,15]<0
    down=np.flatnonzero(closed&~np.r_[False,closed[:-1]])
    up=np.flatnonzero(~closed&np.r_[False,closed[:-1]])
    first=int(down[0]) if len(down) else None
    stable=hits.get('1b_lid_stable_open')
    early=bool(first!=None and (stable==None or first/50<stable))
    report=dict(scene=spec['scene'],variant=spec['variant'],assisted=False,controller='model-only',
             provenance='One predicted chunk and an execution index for every emitted action. No scripted steering or grasp.',
             prompts=1,queries=len(chunks),events=hits,stable=stable,first_close=first,
             premature=early,closes=down.tolist(),opens=up.tolist(),max_command_difference=err,**res)
    atomic(folder/'summary.json',json.dumps(report,indent=2,allow_nan=False))
    print(report,flush=True)
def main():
    spec=read(D/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    assert allowed(D) and spec['variant']=='groot-16demo-1000'
    folder=D/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    folder.mkdir(parents=True)
    random.seed(spec['rng']);np.random.seed(spec['rng']);torch.manual_seed(spec['rng'])
    print(ck,task,flush=True)
    model=load('cuda')
    torch.manual_seed(spec['rng'])
    stream=Stream(lambda batch:predict(model,batch))
    res=run(stream,folder/'run',spec['prefix'],spec['steps'],rate=spec['rate'],local_scene_seed=spec['scene'])
    evidence(stream,folder,spec,res)
if __name__=='__main__':main()


"""Closed-loop generalist evaluation. One checkpoint and one instruction from reset."""
import sys
if __name__=='__main__' and len(sys.argv)==1:
    from generalist_parallel import run_pair
    run_pair(__file__)
    raise SystemExit(0)
import time,re
started=time.monotonic()
from pathlib import Path
import random,sys,os,json,numpy as np,torch
from generalist_public import Model as Public
from generalist_route import Model as Route
from ground_data import CAMS
import hashlib
from night_generalist_ref import evidence
from night_start import allowed,checksum
from confirm_watch import read,atomic
from benchmark import run
from generalist_data import ROOT
from eval_galbot import task,ck

class Stream:
    def __init__(self,policy):
        self.policy=policy
        self.rows=[];self.chunks=[];self.images=[]
    def predict(self,obs):
        # Scene, score and task stage are never passed to the model.
        public={k:np.array(obs[k],copy=True) for k in (*CAMS,'joint_pos','eef_pos','eef_quat','actions')}
        u=self.policy(public)
        assert isinstance(u,np.ndarray) and u.shape==(16,20) and np.isfinite(u).all()
        self.rows.append([np.array(obs[k],copy=True) for k in ('joint_pos','eef_pos','eef_quat','gripper_pos','actions')])
        self.images.append([hashlib.sha256(np.ascontiguousarray(obs[k])).hexdigest() for k in CAMS])
        self.chunks.append(u.copy())
        return u

def trial():
    torch.backends.cuda.matmul.allow_tf32=False
    assert len(sys.argv)==2 and sys.argv[1] in ('0','1')
    side=int(sys.argv[1])
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]['cases'][side]
    assert spec['rate']==50 and spec['prefix'] in (1,2,4)
    assert allowed(root) and allowed(ROOT)
    path=Path(spec['checkpoint'])
    assert checksum(path)==spec['sha256'] and str(ck)==spec['base']
    for k,v in spec['files'].items():assert checksum(Path(k))==v
    folder=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    folder=folder/str(side)
    folder.mkdir(parents=True)
    random.seed(spec['rng']);np.random.seed(spec['rng']);torch.manual_seed(spec['rng'])
    assert spec['family'] in ('public','route') and spec['integration_steps']==1
    Model=Public if spec['family']=='public' else Route
    policy=Model(path,prefix=spec['prefix'])
    assert policy.expert.spec['name']==spec['trained_variant']
    assert spec['variant']==spec['trained_variant']+'-euler1'
    assert policy.expert.spec['flow_steps']==policy.expert.h.num_inference_timesteps==4
    policy.expert.h.num_inference_timesteps=spec['integration_steps']
    assert policy.expert.h.action_decoder.layer2.W[10,:,24:].count_nonzero()==0
    assert policy.expert.h.action_decoder.layer2.b[10,24:].count_nonzero()==0
    stream=Stream(policy)
    # Schedule and scene are environment parameters. The action model sees neither.
    print('GR00T',task,ck,spec['variant'],flush=True)
    torch.manual_seed(spec['rng'])
    result=run(stream,folder/'run',spec['prefix'],spec['steps'],rate=spec['rate'],local_scene_seed=spec['scene'])
    np.savez(folder/'flow.npz',prior=np.stack(policy.priors),raw=np.stack(policy.raws),code=np.stack(policy.codes),context=np.stack(policy.contexts),odometry=np.stack(policy.world))
    atomic(folder/'source.json',json.dumps(dict(prompt=task,base=str(ck),checkpoint=str(path),sha256=spec['sha256'],
        schema=policy.expert.spec['schema'],frame=policy.expert.spec['frame'],body_warp=policy.expert.spec['warp'],prior_pos=policy.expert.spec['prior_pos'],prior_rot=policy.expert.spec['prior_rot'],history=policy.expert.spec['history'],flow_steps=policy.expert.h.num_inference_timesteps,
        files=spec['files']),indent=2))
    evidence(stream,folder,spec,result)
    ports=re.findall(r'\[grpc_policy\] listening on 127\.0\.0\.1:(\d+)',(folder/'run/server.log').read_text(errors='replace'))
    assert len(ports)==1
    stamp=dict(pid=os.getpid(),port=int(ports[0]),start=started,end=time.monotonic(),side=side)
    atomic(folder/'timing.json',json.dumps(stamp,indent=2))
if __name__=='__main__':trial()

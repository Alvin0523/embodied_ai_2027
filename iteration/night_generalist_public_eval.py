"""Closed-loop generalist evaluation. One checkpoint and one instruction from reset."""
from pathlib import Path
import random,sys,os,json,numpy as np,torch
from generalist_public import Model
from night_generalist_pair17 import Stream
from night_generalist_ref import evidence
from night_start import allowed,checksum
from confirm_watch import read,atomic
from benchmark import run
from generalist_data import ROOT
from eval_galbot import task,ck

def trial():
    torch.backends.cuda.matmul.allow_tf32=False
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    assert spec['rate']==50 and spec['prefix'] in (1,2,4)
    assert allowed(root) and allowed(ROOT)
    path=Path(spec['checkpoint'])
    assert checksum(path)==spec['sha256'] and str(ck)==spec['base']
    for k,v in spec['files'].items():assert checksum(Path(k))==v
    folder=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    folder.mkdir(parents=True)
    random.seed(spec['rng']);np.random.seed(spec['rng']);torch.manual_seed(spec['rng'])
    policy=Model(path,prefix=spec['prefix'])
    assert policy.expert.spec['name']==spec['variant']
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
if __name__=='__main__':trial()

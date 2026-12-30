"""One reset or assisted diagnostic per job. Score flags only after termination."""
import sys,os,json
import numpy as np
import torch
from live_worker import Coordinated
from live_model import CK,torchload,atomic
from feedback_model import Head,config,R
from benchmark import run
from ground_data import load,velocity
class Controller(Coordinated):
 def __init__(self,i):
    from eval_galbot import load as load_gr,task,ck
    assert ck==CK
    self.task=task
    self.model=Head(config(i)[0]).cuda().eval()
    self.model.load_state_dict(torchload(R/'models'/f'{i}.pt'))
    self.policy,self.pre,_=load_gr('cuda')
    self.policy.config.use_bf16=False
    self.net=self.policy._groot_model
    self.net.action_head.action_decoder.layer1.register_forward_pre_hook(self.capture)
    self.zero=torch.zeros(1,16,132,device='cuda')
    self.trace=[]
    self.observations=[];self.raw=[];self.state=[]
 def predict(self,obs):
    a=obs['actions']
    self.model.prev=torch.tensor(a[[0,1,2,7,8,9]],device='cuda')[None] if np.any(a) else None
    self.observations.append(np.r_[a,obs['gripper_pos']])
    cmd=super().predict(obs)
    self.raw.append(self.model.raw[0,:4].cpu().numpy())
    self.state.append(obs['joint_pos'].copy())
    return cmd
class Prefix:
 def __init__(self,policy):
    self.policy=policy;self.actions=load(1)[1][:428];self.idx=0
 def predict(self,obs):
    if self.idx<428:
        self.idx+=4
        return self.actions[self.idx-4:self.idx]
    return self.policy.predict(obs)
def main(k):
 i=k%4
 mode,seed=config(i)
 torch.manual_seed(seed)
 assisted=k>=4
 task='assisted' if assisted else 'autonomous'
 fit=json.loads((R/'models'/f'{i}.json').read_text())
 pair=json.loads((R/'models'/f'{i^1}.json').read_text())
 assert fit['draw_hash']==pair['draw_hash'] and fit['seed']==pair['seed']
 m=Controller(i)
 d=R/'results'/f"{task}-{mode}-{seed}-{os.environ['SLURM_JOB_ID']}"
 d.mkdir()
 r=run(Prefix(m) if assisted else m,d/'run',4,2100 if assisted else 1500,rate=50)
 cmd=np.concatenate(m.trace)
 obs=np.stack(m.observations)
 raw=np.concatenate(m.raw)
 np.savez(d/'trace.npz',commands=cmd,readings=obs,raw=raw,state=m.state)
 xyz=cmd[:,[0,1,2,7,8,9]]
 clipped=int((np.abs(xyz-raw)>1e-5).any(1).sum())
 hits={e['point']:e['sim_time_s'] for e in map(json.loads,next(d.rglob('events.jsonl')).open()) if e.get('type')=='score_point'}
 valid=(not assisted) or (hits.get('1b_lid_stable_open',1e6)<=8.56 and hits.get('2_part_lifted_1cm',1e6)>8.56)
 prev_error=np.max(abs(obs[1:,:16]-cmd[3:-1:4,:16]))
 initial=None
 if assisted:
    a=load(1)[1]
    assert np.allclose(obs[0,[0,1,2,7,8,9]],a[427,[0,1,2,7,8,9]],atol=1e-5)
    initial=float(np.linalg.norm(a[428,7:10]-cmd[0,7:10])*1000)
 mtr=dict(clipped_ticks=clipped,raw_abs_max=float(abs(raw).max()),mode=mode,seed=seed,condition=task,valid=valid,steps=r['steps'],complete=r['complete'],scores=hits,first_right_deviation_mm=initial,close_commands=int((cmd[:,15]<0).sum()),readback_max=float(prev_error),right_command_span_m=float(np.linalg.norm(cmd[:,7:10]-cmd[0,7:10],axis=1).max()),base_speed_mps=float(np.linalg.norm(velocity(cmd[:350])[:,:2],axis=1).mean()))
 atomic(d/'summary.json',mtr)
 print(mtr)
if __name__=='__main__':main(int(sys.argv[1]))

"""Assisted diagnostics only. Policy sees observation history from the normal client."""
from contact_model import *
from ground_data import load,mark,record,cv2,CAMS
from benchmark import run
from collections import deque
import json
class Pickup:
 def __init__(self,i,pool):
    mode,seed=config(i)
    fit=json.loads((R/'models'/f'{pool}-{i}.json').read_text())
    pair=json.loads((R/'models'/f'{pool}-{i^1}.json').read_text())
    assert fit['draw_hash']==pair['draw_hash'] and fit['seed']==pair['seed']==seed
    self.model=Contact(mode).cuda().eval()
    self.model.load_state_dict(torchload(R/'models'/f'{pool}-{i}.pt'))
    self.hist=deque(maxlen=3)
    self.trace=[]
 def observe(self,obs):
    self.hist.append(cv2.resize(obs[CAMS[2]],(96,96),interpolation=cv2.INTER_AREA))
 @torch.no_grad()
 def predict(self,obs):
    self.observe(obs)
    img=torch.tensor(np.stack([self.hist[0],self.hist[-1]]))[None].cuda()
    raw=torch.tensor(obs['joint_pos']).float().reshape(1,77)
    o,s,prev=features(raw,torch.tensor(obs['actions']).reshape(1,19))
    a,unbounded=self.model.infer(img,s.cuda(),prev.cuda(),o.cuda())
    cmd=a[0].cpu().numpy()
    assert np.isfinite(cmd).all() and cmd.shape==(16,20)
    assert np.min(np.linalg.norm(cmd[:,[3,4,5,6,10,11,12,13]].reshape(-1,4),axis=1))>.99
    self.trace.append((cmd[:4],unbounded[0,:4].cpu().numpy(),obs['gripper_pos'],o[0,0,:,:3,3].numpy()))
    return cmd
class Fixture:
 def __init__(self,model,actions):
    self.model=model;self.actions=actions;self.j=0
 def predict(self,obs):
    if self.j<len(self.actions):
        self.model.observe(obs)
        self.j+=4
        return self.actions[self.j-4:self.j]
    return self.model.predict(obs)
def trial(i,pool,ep):
 mode,seed=config(i)
 assert record(ep)['split']=='train'
 _,a,_=load(ep)
 g=mark(a)[2];cut=(g-8)//4*4
 m=Pickup(i,pool)
 d=R/'results'/f"{pool}-{mode}-{seed}-{ep}-{os.environ['SLURM_JOB_ID']}"
 d.mkdir()
 result=run(Fixture(m,a[:cut]),d/'run',4,cut+240,rate=50)
 cmd,raw,grips,poses=map(np.array,zip(*m.trace))
 cmd=cmd.reshape(-1,20);raw=raw.reshape(-1,6)
 np.savez(d/'trace.npz',cmd=cmd,raw=raw,grips=grips,poses=poses)
 events=next(d.rglob('events.jsonl'))
 hits={e['point']:e['sim_time_s'] for e in map(json.loads,events.open()) if e.get('type')=='score_point'}
 t=cut/50
 valid=hits.get('1b_lid_stable_open',1e6)<=t and hits.get('2_part_lifted_1cm',1e6)>t
 lift=hits.get('2_part_lifted_1cm',-1)
 close=np.flatnonzero(cmd[:,15]<0)
 prior=(cmd[:max(0,round((lift-t)*50)),15]<0).sum()
 clipped=int((np.abs(cmd[:,[0,1,2,7,8,9]]-raw)>1e-5).any(1).sum())
 stats=dict(pool=pool,mode=mode,seed=seed,assist_demo=ep,assisted=True,steps=result['steps'],cut=t,valid=valid,scores=hits,first_close_s=round(float(close[0])/50,2) if len(close) else None,close_ticks=int(len(close)),before_lift=int(prior),inspect_lift=bool(valid and lift>t and prior>=4),clipped_ticks=clipped,right_target_max_m=float(np.linalg.norm(cmd[:,7:10]-cmd[0,7:10],axis=1).max()),right_tracking_mm=float(np.linalg.norm(poses[:,1]-cmd[::4,7:10],axis=1).mean()*1000),gripper_max=float(grips[:,1].max()),initial_mm=float(np.linalg.norm(cmd[0,7:10]-a[cut,7:10])*1000))
 atomic(d/'summary.json',stats)
 print(stats)
if __name__=='__main__':
 k=int(sys.argv[1]);trial(k%4,sys.argv[2],int(sys.argv[3+k//4]))

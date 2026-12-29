"""Assisted practice only. Replay through a verified grasp. Then run a learned controller."""
from wipe_fit import Net,inputs,state,encode,visual,torch,W,np,projection
from geometry import decode
from live_model import wheels
from joint_features import Whole,CAMS
from heading_trace import Record
from benchmark import run
from confirm_watch import read,atomic
from mv_schedule import pending
from sponge_audit import evidence
from pathlib import Path
import json,os,sys
class Wipe:
    def __init__(self,k,cmd,close,boost=1.):
        self.k=k;self.close=close;self.cut=close+124
        self.prefix=cmd[:self.cut].copy()
        self.history=[];self.cmd=[];self.log=[]
        self.backbone=Whole()
        self.proj=projection().cuda()
        self.models=[]
        self.failed=None;self.armed=False;self.miss=0;self.boost=boost
        for i in (2*k,2*k+1):
            z=torch.load(W/'models'/f'{i}.pt',weights_only=True,map_location='cpu')
            assert z['info']['mode']==k
            net=Net();net.load_state_dict(z['net']);self.models.append((net.cuda().eval(),z))
    @torch.inference_mode()
    def predict(self,obs):
        t=4*len(self.cmd);angle=float(obs['gripper_pos'][1]);height=float(obs['eef_pos'][1,2])
        self.history.append((angle,height))
        if t<self.cut:out=self.prefix[t:t+4]
        else:
            prev=torch.from_numpy(self.cmd[-1][-1:]).float()
            if t==self.cut:
                a=np.array(self.history[-6:])
                self.armed=bool(np.all((a[:,0]>.85)&(a[:,0]<1.665)) and min(a[:,1])-self.history[self.close//4][1]>.08)
                print('handoff',t,self.armed,angle,height,flush=True)
                if not self.armed:self.failed=t
            self.miss=0 if .85<angle<1.665 else self.miss+1
            if self.miss>=4 and self.failed is None:
                self.failed=t;print('lost load',t,angle,flush=True)
            if self.failed is not None:
                hold=prev.repeat(4,1);hold[:,16:]=0.;out=hold.numpy()
            else:
                raw=torch.tensor(obs['joint_pos']).float()[None]
                d=self.backbone.build({c:obs[c][None] for c in CAMS},raw)
                v=visual(d['vl'],d['image'],self.proj).cpu()
                arm=state(raw,prev)
                x=inputs(arm,v,torch.tensor([float(t-self.close)]));ref=arm[:,18:36]
                targets=[]
                for net,z in self.models:
                    pred=net(((x-z['mx'])/z['sx']).clamp(-5,5).cuda())[0].cpu()*z['sy']+z['my']
                    if self.k==0:pred[:,:18]+=ref
                    targets.append(pred)
                y=torch.stack(targets).mean(0)
                cap=z['cap'];y[:,:18]=ref+torch.clamp(self.boost*(y[:,:18]-ref),-cap,cap)
                vel=torch.clamp(y[:,18:]*self.boost,-z['vel'],z['vel'])
                vel=torch.where(vel.abs()<.013,0.,vel)
                if hasattr(self,'transfer'):
                    self.transfer.correct(self.cmd,self.close,arm,ref,cap,y,vel)
                if hasattr(self,'anchor'):
                    self.anchor.correct(obs,ref,cap,y,vel)
                hand=prev[:,14:16].sign().repeat(4,1)
                hand[:,1]=-1.
                out=decode(torch.cat([y[:,:18],hand,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)[:4].numpy()
                self.log.append([t,angle,height,*vel[0].tolist(),*y[0,3:6].tolist()])
            assert (out[:,15]<0).all()
        assert out.shape==(4,20) and np.isfinite(out).all()
        if hasattr(self,'anchor'):self.anchor.observe(obs,out)
        self.cmd.append(out.copy());return out
def main(idx,key):
    assert pending() and not (W/'STOP').exists()
    row=read(W/(key+'.json'))[idx]
    p=Path(row['source']);s=read(p/'summary.json')
    assert evidence(s,p)=='hold candidate' and s['plausible_start'] and not s['early']
    with np.load(p/'trace.npz') as z:cmd=z['cmd'].astype('f')
    policy=Wipe(row['model'],cmd,s['next_grip'],row.get('boost',1.))
    if row.get('anchor'):
        from wipe_anchor import Anchor
        assert not row.get('variant')
        policy.anchor=Anchor(row['anchor'],row['seed'],row.get('low'),row.get('clearance'),row.get('zone'))
        if row.get('local_low'):
            policy.anchor.local_low=True
            if row.get('pivot'):
                from wipe_tilt import Pivot
                policy.anchor.pivot=Pivot(row['zone'])
                policy.anchor.dwell=row.get('dwell',False)
                policy.anchor.unload_enabled=row.get('unload',False)
                policy.anchor.min_samples=row.get('min_samples',8)
                assert policy.anchor.min_samples in (6,8)
                if row.get('transport_limit') is not None:
                    assert key=='w14' and .001<=row['transport_limit']<=.006
                    policy.anchor.transport_limit=row['transport_limit']
    if row.get('variant'):
        from wipe_transfer import Transfer
        policy.transfer=Transfer(row['variant'])
        if 'earlier' in row['variant']:
            policy.cut=policy.close+80
    dest=W/'assisted'/f"{key}-{idx}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    model=Record(policy);total=policy.cut+row['ticks']
    result=run(model,dest/'run',4,total,rate=50,local_scene_seed=s['scene'])
    model.save(dest/'robot.npz',4)
    rows=[json.loads(q) for q in next(dest.rglob('events.jsonl')).read_text().splitlines()]
    hits={r['point']:r['sim_time_s'] for r in rows if r.get('type')=='score_point'}
    sent=np.array([r['values'] for r in rows if r.get('type')=='action'])
    issued=np.concatenate(policy.cmd)[:result['steps']]
    assert np.allclose(sent,issued,rtol=1e-5,atol=1e-5) and np.array_equal(issued[:policy.cut],cmd[:policy.cut])
    np.savez(dest/'trace.npz',cmd=issued,log=np.asarray(policy.log))
    if hasattr(policy,'anchor'):np.save(dest/'anchor.npy',np.array(policy.anchor.log))
    if hasattr(policy,'transfer'):np.save(dest/'transfer.npy',np.array(policy.transfer.log))
    valid=policy.armed and s['release_tick']/50<=hits.get('3_part_in_box_stable',float('inf'))<=s['permit']/50<=s['next_grip']/50<=hits.get('4a_sponge_picked_up',float('inf'))<policy.cut/50
    credited=[k for k,t in hits.items() if k.startswith('4b_wipe_') and t>=policy.cut/50 and valid and (policy.failed is None or t<policy.failed/50)]
    summary=dict(**row,trial=idx,batch=key,scene=s['scene'],assisted=True,steps=result['steps'],cut=policy.cut,armed=policy.armed,
            valid=bool(valid),lost=policy.failed,scores=hits,credited=credited,complete=result['complete'])
    if row.get('dwell'):summary['contact_index']=getattr(policy.anchor,'contact_index',None)
    if row.get('unload'):summary['withdraw_index']=getattr(policy.anchor,'withdraw',None)
    atomic(dest/'summary.json',json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main(int(os.environ['SLURM_ARRAY_TASK_ID']),sys.argv[1])

"""Clean native model reload, training alignment regression and simulator screening."""
from joint_model import *
from benchmark import run
from contact_eval import Fixture
class Joint:
 def __init__(self,i,step,output=J,*,checkpoint_dir=None):
    self.mode,self.seed=cfg(i)
    self.m=Whole()
    self.h=self.m.h
    folder=output/'models' if checkpoint_dir is None else Path(checkpoint_dir)
    f=folder/f'{i}-{step}.pt'
    if not f.is_file():raise FileNotFoundError(f)
    z=torchload(f)
    assert z['info']['mode']==self.mode and z['info']['seed']==self.seed and z['info']['step']==step
    self.ad=adapter()
    self.ad.load_state_dict(z['adapter']);self.ad.eval()
    self.stats={k:v.cuda() for k,v in z['stats'].items()}
    with torch.no_grad():
        for k,v in z['heads'].items():self.h.get_parameter(k)[10].copy_(v)
        if self.mode=='lastblock':self.h.model.transformer_blocks[-1].load_state_dict(z['block'])
    self.trace=[]
 def observe(self,obs):pass
 @torch.inference_mode()
 def predict(self,obs):
    a=torch.tensor(obs['actions']).float()[None]
    raw=torch.tensor(obs['joint_pos']).float()[None]
    o=fk(raw)
    d=self.m.build({c:obs[c][None] for c in CAMS},raw)
    d['ctx']=feedback(o,a,torch.tensor([not bool(a.any())])).cuda()
    d['origin']=o.cuda()
    return self.action(d)
 @torch.inference_mode()
 def action(self,d):
    a,r=predict(self.h,self.ad,d,self.stats)
    out=a[0].cpu().numpy()
    assert out.shape==(16,20) and np.isfinite(out).all()
    assert np.min(np.linalg.norm(out[:,[3,4,5,6,10,11,12,13]].reshape(-1,4),axis=1))>.99
    self.trace.append((out[:4],r[0,:4].cpu().numpy(),d['origin'][0,0,:,:3,3].cpu().numpy()))
    return out
 def check(self):
    f=next(r for r in entries() if r['pool']=='dev')
    path='%03d'%int(f['episode'])
    d=torchload(J/'features'/(path+'.pt'))
    j=5
    with np.load(J/'frames'/(path+'.npz')) as z:
        obs={c:z[c][j] for c in CAMS}
    obs.update(joint_pos=d['raw'][j].numpy(),actions=d['prev'][j,:19].numpy())
    a=self.predict(obs)
    o=fk(d['raw'][j:j+1])
    ctx=feedback(o,d['prev'][j:j+1],torch.tensor([False]))
    b=self.action(dict(**{k:d[k][j:j+1].cuda() for k in ['vl','att','image','state']},ctx=ctx.cuda(),origin=o.cuda()))
    diff=float(np.max(np.abs(a-b)))
    print('Reload difference',diff,flush=True)
    assert diff<.005
    self.trace=[]
def test(k,step):
 i=k%4;mode,seed=cfg(i)
 info=json.loads((J/'models'/f'{i}-{step}.json').read_text())
 peer=json.loads((J/'models'/f'{i^1}-{step}.json').read_text())
 assert info['draw_hash']==peer['draw_hash']
 c=Joint(i,step)
 c.check()
 tag='autonomous' if k<4 else 'assisted'
 folder=J/'results'/f"{tag}-{mode}-{seed}-{step}-{os.environ['SLURM_JOB_ID']}"
 folder.mkdir()
 if k<4:
    cutoff=0;client=c;limit=1700
 else:
    assert record(68)['split']=='train'
    _,a,_=load(68)
    cutoff=(mark(a)[2]-8)//4*4
    client=Fixture(c,a[:cutoff]);limit=cutoff+552
 res=run(client,folder/'run',4,limit,rate=50)
 cmd,r,pose=map(np.array,zip(*c.trace))
 cmd=cmd.reshape(-1,20);raw=r.reshape(-1,6)
 np.savez(folder/'trace.npz',cmd=cmd,raw=raw,poses=pose)
 hits={e['point']:e['sim_time_s'] for e in map(json.loads,next(folder.rglob('episode_000000/events.jsonl')).open()) if e.get('type')=='score_point'}
 t=cutoff/50
 valid=k<4 or (hits.get('1b_lid_stable_open',1e6)<=t and hits.get('2_part_lifted_1cm',1e6)>t)
 lift=hits.get('2_part_lifted_1cm',-1)
 raw_limit=int((np.abs(cmd[:,[0,1,2,7,8,9]]-raw)>1e-5).any(1).sum())
 detail=dict(step=step,mode=mode,seed=seed,condition=tag,valid=valid,scores=hits,assisted_prefix=cutoff,sim_steps=res['steps'],limited=raw_limit,right_close_ticks=int((cmd[:,15]<0).sum()),before_lift=int((cmd[:max(0,round((lift-t)*50)),15]<0).sum()),speed=float(np.linalg.norm(velocity(cmd[:350])[:,:2],axis=1).mean()))
 atomic(folder/'summary.json',detail);print(detail,flush=True)
 # Analysis is isolated from and runs only after the saved autonomous result.
 if k<4:
    try:
        from joint_probe import probe
        probe(c,step)
    except Exception:
        import traceback
        traceback.print_exc()
        print('Camera probe incomplete. Retain the independent simulator result.',flush=True)
if __name__=='__main__':test(int(sys.argv[1]),int(sys.argv[2]))

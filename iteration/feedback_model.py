"""Whole-body absolute pose supervision with optional measured-state correction."""
from anchor_model import loadset,measure
from live_model import torch,nn,F,wheels,base,encode,decode,atomic,torchload
from pathlib import Path
import hashlib,sys,os
R=Path('out/feedback')
def config(i):
 return ('absolute','feedback')[i%2],(27,42)[i//2]
class Head(nn.Module):
 def __init__(self,mode):
    super().__init__()
    self.mode=mode
    self.net=nn.Sequential(nn.Linear(1024+24,512),nn.LayerNorm(512),nn.SiLU(),nn.Linear(512,320),nn.SiLU(),nn.Linear(320,30))
    for n,s in [('mx',1024),('sx',1024),('mu',21),('sd',21),('lo',6),('hi',6),('limit',6)]:self.register_buffer(n,torch.zeros(s))
 def predict(self,x,o,p):
    measured=o[:,0,:,:3,3].flatten(1)
    delta=((p-measured)/.04).clamp(-4,4)
    state=torch.cat([((measured-self.mu[:6])/self.sd[:6]).clamp(-4,4),o[:,0,:,:2,:3].flatten(1),delta],1)
    xx=(x.float()-self.mx)/self.sx
    pred=self.net(torch.cat([xx.clamp(-6,6),state[:,None].expand(-1,16,-1)],-1))
    z=pred[:,:,:21]*self.sd+self.mu
    local=measured[:,None]+pred[:,:,21:27]*.06
    return z,local,pred[:,:,27:]
 @torch.no_grad()
 def infer(self,x,o,p=None):
    if p is None:p=self.prev
    if p is None:p=o[:,0,:,:3,3].flatten(1)
    z,local,events=self.predict(x,o,p)
    # No integration of predicted deltas. The absolute output anchors each chunk.
    if self.mode=='feedback':
        z[:,:,:6]+=.55*(local-z[:,:,:6]).clamp(-self.limit,self.limit)
    xyz=z[:,:,:6]
    raw=xyz.clone()
    xyz.copy_(xyz.clamp(self.lo,self.hi))
    self.raw=raw
    grip=torch.where(events[:,:,:2]>0,-1.,1.)
    drive=torch.where(events[:,:,2:]>0,0.,z[:,:,18:21])
    return decode(torch.cat([z[:,:,:18],grip,wheels(drive)],-1),o,'absolute6')
def train(i):
 mode,seed=config(i)
 torch.manual_seed(seed)
 torch.set_float32_matmul_precision('high')
 d=loadset('pilot96');dev=loadset('dev')
 assert len(d['episode'].unique())==96 and len(dev['episode'].unique())==49
 assert not torch.isin(d['episode'].unique(),dev['episode'].unique()).any()
 m=Head(mode).cuda()
 x,o,p,y=[d[k] for k in ['tokens','origin','prev','y']]
 sample=x[:,0].float()
 m.mx.copy_(sample.mean(0));m.sx.copy_(sample.std(0).clamp_min(1e-4))
 z=torch.cat([encode(y,o,'absolute6')[...,:18],base(y)],-1)
 pos=z[:,:,:6].flatten(0,1)
 m.mu.copy_(z.mean((0,1)));m.sd.copy_(z.std((0,1)).clamp_min(.002))
 m.lo.copy_(pos.amin(0));m.hi.copy_(pos.amax(0))
 m.limit.copy_(torch.quantile((z[:,0,:6]-o[:,0,:,:3,3].flatten(1)).abs(),.95,dim=0))
 g=y[...,14:16]<0
 target=torch.cat([g,base(y).norm(dim=-1,keepdim=True)<.02],-1).float()
 weight=1.+(d['offset']<200).float()+2*(g[:,0]!=g[:,-1]).any(-1).float()
 steps=4000
 indices=torch.multinomial(weight.cpu(),steps*64,replacement=True,generator=torch.Generator().manual_seed(seed)).view(steps,64).cuda()
 digest=hashlib.sha256(indices.cpu().numpy().tobytes()).hexdigest()
 opt=torch.optim.AdamW(m.parameters(),lr=.0005,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0005,total_steps=steps,pct_start=.08)
 print(mode,seed,len(x),digest,flush=True)
 for step,j in enumerate(indices,1):
    a,local,e=m.predict(x[j],o[j],p[j]+torch.randn_like(p[j])*.025)
    err=((a-z[j])/m.sd).square()
    loss=err[...,:6].mean()+err[...,6:18].mean()+err[...,18:].mean()+F.binary_cross_entropy_with_logits(e,target[j])
    loss+=.35*F.smooth_l1_loss(local/.04,z[j,:,:6]/.04)
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step();sched.step()
    if step%1000==0:print(step,loss.item(),flush=True)
 m.eval()
 for i in (i,i+1):
    mode=config(i)[0]
    m.mode=mode
    scores=measure(m,dev)
    f=R/'models'/f'{i}.pt'
    torch.save(m.state_dict(),f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
    check=Head(mode).cuda().eval();check.load_state_dict(torchload(f))
    assert torch.allclose(check.infer(x[:4],o[:4],p[:4]),m.infer(x[:4],o[:4],p[:4]),atol=1e-4)
    for offset in (-2.,0.,2.):
       q=check.infer(x[:256],o[:256],p[:256]+offset)
       xyz=q[:,:,[0,1,2,7,8,9]]
       assert torch.isfinite(q).all() and (xyz<=m.hi).all() and (xyz>=m.lo).all()
    atomic(f.with_suffix('.json'),dict(mode=mode,seed=seed,steps=steps,draw_hash=digest,dev=scores))
    print('PASS',scores)
if __name__=='__main__':train(int(sys.argv[1]))

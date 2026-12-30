"""Screen position reference only. A shared GR00T feature cache feeds a whole-body flow head."""
from live_model import torch,nn,F,wheels,base,encode,decode,atomic,torchload
from anchor_pack import R
import sys,os,time
def config(i):
 return ('wrist','command')[i%2],(27,42)[i//2]
class Head(nn.Module):
 def __init__(self,mode):
    super().__init__()
    self.mode=mode
    self.feat=nn.Sequential(nn.Linear(1030,320),nn.LayerNorm(320),nn.SiLU(),nn.Linear(320,192),nn.SiLU())
    self.events=nn.Linear(192,3)
    self.field=nn.Sequential(nn.Linear(214,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,21))
    for n,s in [('mx',1024),('sx',1024),('mu',21),('sd',21)]:self.register_buffer(n,torch.zeros(s))
 def ref(self,o,p):
    if self.mode=='wrist':return o
    r=o.clone()
    r[:,0,:,:3,3]=p.reshape(-1,2,3)
    return r
 def context(self,x,o,p):
    delta=((p-o[:,0,:,:3,3].flatten(1))/.05).clamp(-6,6)
    return self.feat(torch.cat([((x.float()-self.mx)/self.sx).clamp(-8,8),delta[:,None].expand(-1,16,-1)],-1))
 def vel(self,h,z,t):
    return self.field(torch.cat([h,z,t.expand_as(z[...,:1])],-1))
 @torch.no_grad()
 def infer(self,x,o,p=None):
    if p is None:p=self.prev
    if p is None:p=o[:,0,:,:3,3].flatten(1)
    h=self.context(x,o,p)
    z=h.new_zeros(len(x),16,21)
    for k in range(4):z=z+self.vel(h,z,h.new_tensor(k/4))/4
    z=z*self.sd+self.mu
    e=self.events(h)
    g=torch.where(e[...,:2]>0,-1.,1.)
    v=torch.where(e[...,2:]>0,0.,z[...,18:])
    return decode(torch.cat([z[...,:18],g,wheels(v)],-1),self.ref(o,p),'relative6')
def loadset(k):
 return {n:t.cuda() for n,t in torchload(R/'data'/f'{k}.pt').items()}
@torch.no_grad()
def measure(m,d):
 y=d['y']
 pred=torch.cat([m.infer(x,o,p) for x,o,p in zip(*[d[k].split(256) for k in ['tokens','origin','prev']])])
 assert torch.isfinite(pred).all()
 out={}
 for key,sel in [('all',d['time']>=0),('before',(d['offset']<0)&(d['offset']>=-16)),('contact',(d['offset']>=0)&(d['offset']<16))]:
    a,b=pred[sel,:4],y[sel,:4]
    err=(a[...,7:10]-b[...,7:10]).norm(dim=-1).mean(1)*1000
    hold=(d['prev'][sel,None,3:]-b[...,7:10]).norm(dim=-1).mean(1)*1000
    out[key]=dict(rows=len(a),right_mm=float(err.mean()),hold_mm=float(hold.mean()),base_mps=float((base(a)-base(b))[...,:2].norm(dim=-1).mean()),close_fraction=float((a[...,15]<0).float().mean()),true_close_fraction=float((b[...,15]<0).float().mean()))
 return out
def train(i):
 mode,seed=config(i)
 torch.manual_seed(seed)
 torch.set_float32_matmul_precision('high')
 d=loadset('pilot96')
 dev=loadset('dev')
 assert len(d['episode'].unique())==96 and len(dev['episode'].unique())==49
 assert not torch.isin(d['episode'].unique(),dev['episode'].unique()).any()
 m=Head(mode).cuda()
 x,o,p,y=[d[k] for k in ['tokens','origin','prev','y']]
 sample=x[:,0].float()
 m.mx.copy_(sample.mean(0));m.sx.copy_(sample.std(0).clamp_min(1e-4))
 origin=m.ref(o,p)
 code=encode(y,origin,'relative6')
 q=decode(code,origin,'relative6')
 assert (q[...,[0,1,2,7,8,9]]-y[...,[0,1,2,7,8,9]]).abs().max()<1e-5
 z=torch.cat([code[...,:18],base(y)],-1)
 m.mu.copy_(z.mean((0,1)));m.sd.copy_(z.std((0,1)).clamp_min(.002))
 z=((z-m.mu)/m.sd).clamp(-8,8)
 g=y[...,14:16]<0
 stop=base(y).norm(dim=-1,keepdim=True)<.02
 target=torch.cat([g,stop],-1).float()
 weight=1.+(d['offset']<200).float()+2*(g[:,0]!=g[:,-1]).any(-1).float()
 steps=2500
 indices=torch.multinomial(weight,steps*64,replacement=True).view(steps,64)
 import hashlib
 digest=hashlib.sha256(indices.cpu().numpy().tobytes()).hexdigest()
 opt=torch.optim.AdamW(m.parameters(),lr=.0004,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0004,total_steps=steps,pct_start=.08)
 print(mode,seed,len(x),digest,flush=True)
 for step,j in enumerate(indices,1):
    h=m.context(x[j],o[j],p[j])
    noise=torch.randn_like(z[j]);t=torch.rand(len(j),1,1,device='cuda')
    t[::4]=0;noise[::4]=0
    v=m.vel(h,noise*(1-t)+z[j]*t,t)
    err=(v-(z[j]-noise)).square()
    loss=err[...,:6].mean()+err[...,6:18].mean()+err[...,18:].mean()+F.binary_cross_entropy_with_logits(m.events(h),target[j])
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step();sched.step()
    if step%500==0:print(step,float(loss),flush=True)
 m.eval()
 scores=measure(m,dev)
 f=R/'models'/f'{i}.pt'
 torch.save(m.state_dict(),f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
 check=Head(mode).cuda().eval();check.load_state_dict(torchload(f))
 assert torch.allclose(check.infer(x[:4],o[:4],p[:4]),m.infer(x[:4],o[:4],p[:4]),atol=1e-4)
 atomic(f.with_suffix('.json'),dict(mode=mode,seed=seed,steps=steps,draw_hash=digest,dev=scores))
 print('PASS',scores)
if __name__=='__main__':train(int(sys.argv[1]))

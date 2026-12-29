"""Short-horizon grasp diagnostic. Previous commands are observed, never integrated without an absolute target."""
from contact_frames import R,index,np,sys,hashlib
from live_model import torch,nn,F,wheels,base,encode,decode,atomic,torchload,fk
import os
def config(i):return ('state','wrist')[i%2],(27,42)[i//2]
def features(raw,prev):
 o=fk(raw)
 pos=o[:,0,:,:3,3].flatten(1)
 cmd=prev[:,[0,1,2,7,8,9]]
 state=torch.cat((pos,o[:,0,:,:2,:3].flatten(1),cmd-pos,raw[:,[65,69]]),1)
 return o,state,cmd
def dataset(pool):
 rows=[r for r in index() if r['pool']==pool or (pool=='alltrain' and r['split']=='train')]
 assert len(rows)=={'pilot96':96,'dev':49,'alltrain':802}[pool]
 parts=[]
 for r in rows:
    with np.load(R/'samples'/('%03d.npz'%int(r['episode']))) as f:
        assert np.all(f['episode']==int(r['episode']))
        parts.append({k:torch.from_numpy(f[k]) for k in ['images','raw','prev','y','delta','episode']})
 d={k:torch.cat([z[k] for z in parts]) for k in parts[0]}
 del parts
 d['o'],d['s'],d['prev']=features(d.pop('raw'),d['prev'])
 return {k:v.cuda() for k,v in d.items()}
class Contact(nn.Module):
 def __init__(self,mode):
    super().__init__()
    self.mode=mode
    layers=[]
    for a,b in [(6,32),(32,48),(48,64),(64,64)]:
        layers.extend([nn.Conv2d(a,b,5 if a==6 else 3,2,2 if a==6 else 1),nn.GroupNorm(8,b),nn.SiLU()])
    self.view=nn.Sequential(*layers,nn.Flatten(),nn.Linear(64*6*6,128),nn.LayerNorm(128),nn.SiLU())
    self.pose=nn.Sequential(nn.Linear(26,128),nn.LayerNorm(128),nn.SiLU())
    self.head=nn.Sequential(nn.Linear(256,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,256),nn.SiLU(),nn.Linear(256,16*30))
    for name,size in [('mx',26),('sx',26),('mu',21),('sd',21),('lo',6),('hi',6)]:self.register_buffer(name,torch.zeros(size))
 def forward(self,img,s):
    z=self.pose(((s-self.mx)/self.sx).clamp(-5,5))
    if self.mode=='state':v=torch.zeros_like(z)
    else:
        x=img.permute(0,1,4,2,3).flatten(1,2).float()/127.5-1
        if self.training:x=x*(1+.07*torch.randn(len(x),1,1,1,device=x.device))+.04*torch.randn_like(x)
        v=self.view(x)
    return self.head(torch.cat([z,v],1)).view(-1,16,30)
 @torch.no_grad()
 def infer(self,img,s,prev,o):
    z=self(img,s)
    a=z[:,:,:21]*self.sd+self.mu
    delta=prev[:,None]+.04*z[:,:,21:27]
    # Fuse a local correction with an absolute reference. A persistent reference error decays.
    raw=a[:,:,:6]+.80*(delta-a[:,:,:6]).clamp(-.08,.08)
    a[:,:,:6]=raw.clamp(self.lo,self.hi)
    g=torch.where(z[:,:,27:29]>0,-1.,1.)
    v=torch.where(z[:,:,29:]>0,0.,a[:,:,18:21])
    return decode(torch.cat((a[:,:,:18],g,wheels(v)),-1),o,'absolute6'),raw
@torch.no_grad()
def measure(net,d):
 net.eval()
 p=torch.cat([net.infer(d['images'][j],d['s'][j],d['prev'][j],d['o'][j])[0] for j in torch.arange(len(d['s']),device='cuda').split(256)])
 assert torch.isfinite(p).all()
 y=d['y']
 res={}
 for n,sel in [('approach',d['delta']<-12),('onset',(d['delta']>=-4)&(d['delta']<=8)),('lift',(d['delta']>8)&(d['delta']<=72))]:
    x,t=p[sel,:4],y[sel,:4]
    res[n]=dict(right_mm=float((x[:,:,7:10]-t[:,:,7:10]).norm(dim=-1).mean()*1000),close_rate=float((x[:,:,15]<0).float().mean()),label_rate=float((t[:,:,15]<0).float().mean()))
 return res
def train(i,pool):
 mode,seed=config(i)
 torch.manual_seed(seed)
 torch.set_float32_matmul_precision('high')
 train=dataset(pool);dev=dataset('dev')
 assert not torch.isin(train['episode'].unique(),dev['episode'].unique()).any()
 model=Contact(mode).cuda();s=train['s'];y=train['y']
 model.mx.copy_(s.mean(0));model.sx.copy_(s.std(0).clamp_min(.01))
 z=torch.cat([encode(y,train['o'],'absolute6')[:,:,:18],base(y)],-1)
 model.mu.copy_(z.mean((0,1)));model.sd.copy_(z.std((0,1)).clamp_min(.003))
 model.lo.copy_(z[:,:,:6].amin((0,1)));model.hi.copy_(z[:,:,:6].amax((0,1)))
 yn=(z-model.mu)/model.sd
 rel=(z[:,:,:6]-train['prev'][:,None])/.04
 ev=torch.cat((y[:,:,14:16]<0,base(y).norm(dim=-1,keepdim=True)<.025),-1).float()
 steps=2400 if pool=='pilot96' else 6000
 gen=torch.Generator().manual_seed(seed)
 ids=torch.multinomial(1.+2*(train['delta'].cpu().abs()<=16).float(),64*steps,replacement=True,generator=gen).reshape(steps,64)
 digest=hashlib.sha256(ids.numpy().tobytes()).hexdigest()
 ids=ids.cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0006,total_steps=steps,pct_start=.08)
 print(mode,seed,pool,len(y),digest,flush=True)
 for step,j in enumerate(ids,1):
    x=s[j].clone()
    noise=torch.randn_like(x[:,18:24])*.008
    x[:,18:24]+=noise
    pred=model(train['images'][j],x)
    loss=F.smooth_l1_loss(pred[:,:,:21],yn[j])+F.smooth_l1_loss(pred[:,:,21:27],rel[j]-noise[:,None]/.04)
    loss+=F.binary_cross_entropy_with_logits(pred[:,:,27:],ev[j])
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step();sch.step()
    if step%600==0:print(step,loss.item(),flush=True)
 f=R/'models'/f'{pool}-{i}.pt'
 sc=measure(model,dev)
 torch.save(model.state_dict(),f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
 check=Contact(mode).cuda().eval();check.load_state_dict(torchload(f))
 assert all(torch.equal(a,b) for a,b in zip(check.state_dict().values(),model.state_dict().values()))
 atomic(f.with_suffix('.json'),dict(mode=mode,seed=seed,pool=pool,steps=steps,draw_hash=digest,dev=sc))
 print('PASS',sc)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2])

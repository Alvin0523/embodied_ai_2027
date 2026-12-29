"""End-to-end, three-camera GalBot pickup study.

Matched control learns actions only. In the paired condition the same decoder
also recovers the chunk from an observed +16 frame feature displacement.
Deployment only uses the predicted displacement. Inspired by InSpatio-R2S2R.
"""
import hashlib,json,os,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
D=Path('out/finish/multiview')
class MultiView(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(6,32),(32,48),(48,64),(64,80)]:
            layers.extend([nn.Conv2d(a,b,5 if a==6 else 3,2,2 if a==6 else 1,bias=False),
                           nn.GroupNorm(8,b),nn.SiLU()])
        # Shared convolution, spatial projection for each view. Preserve camera order.
        self.stem=nn.Sequential(*layers,nn.Flatten(),nn.Linear(80*5*5,96),nn.LayerNorm(96),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(3*96,256),nn.SiLU(),nn.Linear(256,192),nn.LayerNorm(192))
        self.body=nn.Sequential(nn.Linear(49,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,96))
        self.motion=nn.Sequential(nn.Linear(288,256),nn.SiLU(),nn.Linear(256,192))
        self.gate=nn.Sequential(nn.Linear(96,192),nn.Sigmoid())
        self.actor=nn.Sequential(nn.Linear(480,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,256),
                                 nn.SiLU(),nn.Linear(256,16*30))
        for k,d in [('mx',49),('sx',49),('mu',21),('sd',21),('low',6),('high',6)]:
            self.register_buffer(k,torch.zeros(d))
    def visual(self,images):
        b=len(images)
        # B x cameras x H x W x (old RGB, current RGB)
        u=images.reshape(-1,72,72,6).permute(0,3,1,2).float()/127.5-1
        return self.fuse(self.stem(u).reshape(b,3*96))
    def decode(self,z,body,dz):
        return self.actor(torch.cat((z,body,dz*self.gate(body)),1)).view(-1,16,30)
    def forward(self,images,x):
        z=self.visual(images)
        h=self.body(((x-self.mx)/self.sx).clamp(-5.,5.))
        dz=self.motion(torch.cat([z,h],1))
        return self.decode(z,h,dz),z,h,dz
    def targets(self,out,x):
        y=out[:,:,:21]*self.sd+self.mu
        delta=x[:,None,18:24]+.04*out[:,:,21:27]
        absolute=y[:,:,:6]
        xyz=(absolute+.8*(delta-absolute).clamp(-.08,.08)).clamp(self.low,self.high)
        return torch.cat([xyz,y[:,:,6:21],out[:,:,27:30]],2)
def photos(im,i):
    return torch.cat([im[i-2],im[i]],dim=-1)
def objective(p,target,rel,flags):
    l=F.smooth_l1_loss(p[:,:,:21],target,reduction='none')
    d=F.smooth_l1_loss(p[:,:,21:27],rel,reduction='none')
    f=F.binary_cross_entropy_with_logits(p[:,:,27:],flags,reduction='none')
    cost=l.mean(2)+d.mean(2)+f.mean(2)+.55*d[:,:,3:].mean(2)+.4*f[:,:,1]+.2*l[:,:,12:18].mean(2)
    return .6*cost[:,:4].mean()+.4*cost.mean()
@torch.no_grad()
def evaluate(net,im,x,a,t,rows):
    net.eval()
    pred=torch.cat([net.targets(net(photos(im,b),x[b])[0],x[b]) for b in rows.split(256)])
    y=a[rows]
    offset=t[rows];err=(pred[:,:,3:6]-y[:,:,3:6]).norm(dim=-1)*1000
    grip=pred[:,0,22]>0
    early=(offset<-8)&(y[:,0,22]>0)
    hit=(offset>=0)&(offset<=8)
    pre=offset<-20;near=(offset>=-20)&(offset<=8)
    out=dict(approach=float(err[pre,:4].mean()),near=float(err[near,:4].mean()),mean16=float(err.mean()),
        false_close=float(grip[early].float().mean()),onset_recall=float(grip[hit].float().mean()))
    out['ranking']=out['approach']+out['near']+80*out['false_close']+20*(1-out['onset_recall'])
    return out
def train(k,smoke=False):
    paired=bool(k//2);seed=923+k%2
    device='cpu' if smoke else 'cuda'
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    ck=torch.load(D/'data.pt',mmap=True,map_location='cpu',weights_only=True)
    im,x,a,ep,t,j,dev=(ck[i] for i in ['im','x','a','ep','t','j','dev'])
    tr=j[~dev[j]];va=j[dev[j]]
    assert len(ep[tr].unique())==802 and len(ep[va].unique())==49
    assert not torch.isin(ep[tr],ep[va].unique()).any()
    assert torch.equal(ep[j+4],ep[j]) and torch.equal(t[j+4],t[j]+16)
    if smoke:tr=tr[:120];va=va[:120]
    model=MultiView()
    y=a[tr,:,:21]
    model.mx.copy_(x[tr].mean(0));model.sx.copy_(x[tr].std(0).clamp_min(.009))
    model.mu.copy_(y.mean((0,1)));model.sd.copy_(y.std((0,1)).clamp_min(.004))
    model.low.copy_(y[:,:,:6].amin((0,1)));model.high.copy_(y[:,:,:6].amax((0,1)))
    model.to(device,memory_format=torch.channels_last)
    im,x,a,t,va=(v.to(device) for v in (im,x,a,t,va))
    target=(a[:,:,:21]-model.mu)/model.sd
    flags=torch.stack([a[:,:,21]<0,a[:,:,22]<0,a[:,:,18:21].norm(dim=2)<.025],-1).float()
    steps,bs=(3,8) if smoke else (3600,128)
    # Both arms receive exactly the same windows. Additional contact sampling is shared.
    sample=torch.Generator().manual_seed(seed)
    weights=1.+1.5*(ck['t'][tr].abs()<=20).float()
    ix=tr[torch.multinomial(weights,steps*bs,replacement=True,generator=sample)].reshape(steps,bs)
    key=hashlib.sha256(ix.numpy().tobytes()).hexdigest()
    ix=ix.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.007,fused=not smoke)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0009,total_steps=steps,pct_start=.08) if not smoke else None
    best=1e10;started=time.time()
    file=D/'models'/f'{k}.pt'
    print('start',k,seed,paired,len(tr),len(va),key,flush=True)
    if not smoke and file.exists() and file.with_suffix('.json').exists():
        saved=torch.load(file,map_location='cpu',weights_only=True)
        assert saved['info']==json.loads(file.with_suffix('.json').read_text())
        assert saved['info']['draw']==key and saved['info']['paired']==paired and saved['info']['seed']==seed
        MultiView().load_state_dict(saved['net'])
        print('verified earlier fit',k,flush=True)
        return
    for step,i in enumerate(ix,1):
        model.train()
        pic=photos(im,i)
        obs=x[i].clone()
        eps=.006*torch.randn_like(obs[:,18:24])
        obs[:,18:24]+=eps;obs[:,36:42]+=eps
        rel=(a[i,:,:6]-obs[:,None,18:24])/.04
        # One shared color transform across time, fitted without evaluation frames.
        gain=1+.046*torch.randn((len(i),3,1,1,1),device=device)
        shift=4*torch.randn_like(gain)
        def aug(u):return (u.float()*gain+shift).clamp(0,255)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=not smoke and torch.cuda.is_bf16_supported()):
            out,z,h,dz=model(aug(pic),obs)
            loss=objective(out,target[i],rel,flags[i])
            if paired:
                with torch.no_grad():
                    future=model.visual(aug(photos(im,i+4)))
                reverse=model.decode(z,h,future-z)
                inverse=objective(reverse,target[i],rel,flags[i])
                loss=.7*loss+.3*inverse+.2*F.smooth_l1_loss((z+dz).float(),future.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if schedule:schedule.step()
        if step%450==0 or step==steps:
            result=evaluate(model,im,x,a,t,va)
            print(step,round(time.time()-started,1),float(loss.detach()),result,flush=True)
            if result['ranking']<best:
                best=result['ranking']
                info=dict(k=k,seed=seed,paired=paired,draw=key,step=step,train=802,dev=49,**result)
                if not smoke:
                    torch.save(dict(net=model.state_dict(),info=info),file.with_suffix('.tmp'))
    if smoke:return
    file.with_suffix('.tmp').replace(file)
    verify=MultiView()
    verify.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['net'])
    file.with_suffix('.pending').write_text(json.dumps(info,indent=2,allow_nan=False))
    file.with_suffix('.pending').replace(file.with_suffix('.json'))
    print('verified',info)
if __name__=='__main__':
    if '--smoke' in sys.argv:
        train(0,True);train(2,True)
    else:train(int(os.environ['SLURM_ARRAY_TASK_ID']))


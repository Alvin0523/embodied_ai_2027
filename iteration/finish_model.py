"""Learn descent, hand withdrawal and next grasp from aligned head and wrist evidence."""
from finish_pack import F as ROOT,torch
from torch import nn
import torch.nn.functional as fn
import json,os
def cfg(i):return dict(seed=171+i%2,delta=bool(i&2),lookahead=bool(i&4))
class Finish(nn.Module):
    def __init__(self):
        super().__init__()
        stages=[]
        for a,b in [(6,32),(32,48),(48,64),(64,80)]:
            stages+=[nn.Conv2d(a,b,5 if a==6 else 3,2,2 if a==6 else 1,groups=2),nn.GroupNorm(8,b),nn.SiLU()]
        self.rgb=nn.Sequential(*stages)
        self.view=nn.ModuleList([nn.Sequential(nn.Linear(640,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,80)) for _ in range(2)])
        # Head camera only, independent of the proprioceptive and command inputs.
        self.visible=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
        self.state=nn.Sequential(nn.Linear(40,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.mix=nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.aux=nn.Linear(192,8)
        self.motion=nn.Sequential(nn.Linear(200,192),nn.SiLU(),nn.Linear(192,4*24))
    def forward(self,img,x):
        v=self.rgb(img).reshape(len(x),2,-1)
        cells=[f(v[:,k]) for k,f in enumerate(self.view)]
        z=self.mix(torch.cat(cells+[self.state(x)],1))
        aux=self.aux(z)
        return self.motion(torch.cat([z,aux],1)).reshape(-1,4,24),aux,self.visible(cells[0]).flatten()
def normalized(im):
    return im.permute(0,1,4,2,3).flatten(1,2).float()/127.5-1
def train(i):
    c=cfg(i);torch.manual_seed(c['seed'])
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.allow_tf32=True
    d=torch.load(ROOT/'data.pt',weights_only=True,map_location='cpu')
    tr,va=[torch.where(d['dev']==dev)[0] for dev in [False,True]]
    counts=[d['episode'][j].unique().numel() for j in (tr,va)]
    assert counts[0]>620 and counts[1]>=32 and not torch.isin(d['episode'][tr].unique(),d['episode'][va]).any()
    print(i,c,counts,len(tr),len(va),torch.cuda.get_device_name())
    a=d['target'].reshape(-1,4,4,23).mean(2)
    after=d['after'];until=d['until']
    prev=d['x'][:,18:36]
    # The two additional inputs are signs of the actual previously issued commands.
    p=torch.arange(len(after));prior=(p-1).clamp_min(0);first=d['episode']!=d['episode'][prior];first[0]=True
    signs=d['target'][prior,3,21:].clone();signs[first]=d['target'][first,0,21:]
    x=torch.cat((d['x'],signs),1)
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.022)
    x=((x-mx)/sx).clamp(-5,5)
    y=a[:,:,:21].clone()
    if c['delta']:y[:,:,:18]-=prev[:,None]
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.008)
    flags=torch.stack((a[:,:,21]<0,a[:,:,22]<0,a[:,:,18:21].norm(dim=2)<.025),2).float()
    future=d['future'];scale=future[tr].std(0).clamp_min(.025)
    future=(future/scale).clamp(-5,5)
    # Weak labels for imminent release, near-sponge acquisition, and a post-release tray view.
    near=((after>=-16)&(after<=10)).float()
    sponge=((until<=10)&(until>=-18)).float()
    seated=(after>=36).float()
    visible_mask=((after<=-4)|((after>=36)&(until>=8))).float()
    weight=torch.where((after.abs()<=24)|(until.abs()<=24),2.,1.)
    y=(y-my)/sy
    im,x,y,flags,future,near,sponge,seated,visible_mask,weight,prev,a,tr,va,my,sy,after,until=[v.cuda() for v in
        (d['im'],x,y,flags,future,near,sponge,seated,visible_mask,weight,prev,a,tr,va,my,sy,after,until)]
    net=Finish().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.01,fused=True)
    epochs=28;schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
    dest=ROOT/'models'/str(i);best=float('inf')
    assert not dest.with_suffix('.json').exists()
    for epoch in range(epochs):
        net.train()
        for j in tr[torch.randperm(len(tr),device='cuda')].split(512):
            imgs=normalized(im[j])
            output,aux,view=net(imgs+torch.randn_like(imgs[:,:,:1,:1])*.035,x[j]+torch.randn_like(x[j])*.025)
            err=fn.smooth_l1_loss(output[:,:,:21],y[j],reduction='none')
            move=err.mean((1,2))+err[:,:,3:6].mean((1,2))+.5*err[:,:,18:].mean((1,2))
            act=fn.binary_cross_entropy_with_logits(output[:,:,21:],flags[j],reduction='none').mean((1,2))
            aim=fn.smooth_l1_loss(aux[:,:6],future[j],reduction='none').mean(1)
            rel=fn.binary_cross_entropy_with_logits(aux[:,6],near[j],reduction='none')
            grab=fn.binary_cross_entropy_with_logits(aux[:,7],sponge[j],reduction='none')
            seen=fn.binary_cross_entropy_with_logits(view,seated[j],reduction='none')*visible_mask[j]
            loss=(weight[j]*(move+.5*act+.20*(rel+grab)+.16*seen+(.45 if c['lookahead'] else 0.)*aim)).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        schedule.step()
        if epoch%2==0:continue
        with torch.inference_mode():
            net.eval()
            o,h,v=[torch.cat(xs) for xs in zip(*[net(normalized(im[j]),x[j]) for j in va.split(384)])]
            pred=o[:,:,:21]*sy+my
            if c['delta']:pred[:,:,:18]+=prev[va,None]
            e=(pred[:,:,3:6]-a[va,:,3:6]).norm(dim=2)
            err=float(e.mean())
            drop=float(e[after[va].abs()<=40].mean())
            grip=float(e[until[va].abs()<=40].mean())
            fp=float((v[after[va]<=-4]>0).float().mean())
            hit=float((v[(after[va]>=36)&(until[va]>=8)]>0).float().mean())
            release=float((h[(after[va]<0)&(after[va]>=-12),6]>0).float().mean())
            premature=float((h[after[va]<-24,6]>0).float().mean())
            score=err+drop+grip+.10*fp+.03*(1-hit)+.03*(1-release)+.15*premature
            if score<best:
                best=score
                info=dict(index=i,config=c,train=counts[0],dev=counts[1],epoch=epoch+1,error=err,drop=drop,pickup=grip,early_view=fp,post_view=hit,release_recall=release,early_release=premature,objective=score)
                torch.save(dict(net=net.state_dict(),mx=mx,sx=sx,my=my.cpu(),sy=sy.cpu(),scale=scale,info=info),dest.with_suffix('.tmp'))
            if epoch%6==1:print(epoch+1,score,best,flush=True)
    assert best<1
    dest.with_suffix('.tmp').replace(dest.with_suffix('.pt'))
    dest.with_suffix('.part').write_text(json.dumps(info,indent=2,allow_nan=False))
    dest.with_suffix('.part').replace(dest.with_suffix('.json'))
    print('ready',info)
if __name__=='__main__':train(int(os.environ['SLURM_ARRAY_TASK_ID']))

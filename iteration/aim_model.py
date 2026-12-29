"""Compare contact goal supervision and two kinds of wrist targets. No score labels."""
from aim_data import state,D,torch,np
from torch import nn
import torch.nn.functional as fn
import os,json

def config(i):
    return dict(seed=611+i%2,relative=bool(i&2),goal=bool(i&4))
def images(im):
    return im.permute(0,1,4,2,3).flatten(1,2).float()/127.5-1
class Aim(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(6,32),(32,48),(48,64),(64,80)]:
            layers+=[nn.Conv2d(a,b,5 if a==6 else 3,2,2 if a==6 else 1),nn.GroupNorm(8,b),nn.SiLU()]
        self.eyes=nn.Sequential(*layers,nn.Flatten(),nn.Linear(80*6*6,192),nn.LayerNorm(192),nn.SiLU())
        self.hand=nn.Sequential(nn.Linear(49,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.image_goal=nn.Sequential(nn.Linear(192,80),nn.SiLU(),nn.Linear(80,4))
        self.mix=nn.Sequential(nn.Linear(292,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.task=nn.Linear(192,7)
        self.out=nn.Sequential(nn.Linear(199,192),nn.SiLU(),nn.Linear(192,96))
    def forward(self,img,x):
        f=self.eyes(img)
        u=self.image_goal(f)
        h=self.mix(torch.cat([f,self.hand(x),u],1))
        task=self.task(h)
        return self.out(torch.cat([h,task],1)).view(-1,4,24),u,task

def fit(i):
    c=config(i);torch.manual_seed(c['seed']);torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    z=torch.load(D/'data.pt',map_location='cpu',weights_only=True)
    tr,va=[torch.where(z['dev']==b)[0] for b in (False,True)]
    assert not torch.isin(z['ep'][tr].unique(),z['ep'][va].unique()).any()
    assert [z['ep'][j].unique().numel() for j in (tr,va)]==[802,49]
    x=z['x'];d=z['offset'];prev=x[:,18:36]
    a=z['a'].reshape(-1,4,4,23).mean(2)
    y=a[:,:,:21].clone()
    if c['relative']:y[:,:,:18]-=prev[:,None]
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.009)
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.007)
    flag=torch.stack([a[:,:,21]<0,a[:,:,22]<0,a[:,:,18:21].norm(dim=2)<.025],2).float()
    local=(z['goal']/.075).clamp(-4,4)
    nextmove=(a[:,-1,3:6]-prev[:,3:6])/.045
    contact=((d>=-8)&(d<=12)).float()
    weight=torch.where(d.abs()<=20,2.,1.)
    x=((x-mx)/sx).clamp(-5,5)
    im,x,y,flag,local,nextmove,contact,weight,d,prev,a,tr,va,my,sy=[v.cuda() for v in (z['im'],x,(y-my)/sy,flag,local,nextmove,contact,weight,d,prev,a,tr,va,my,sy)]
    print(i,c,len(tr),len(va),flush=True)
    net=Aim().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.008,fused=True)
    epochs=32;sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0012,total_steps=epochs*len(tr.split(384)),pct_start=.08)
    dest=D/str(i)
    assert not dest.with_suffix('.pt').exists()
    best=100.
    for epoch in range(epochs):
        net.train()
        for j in tr[torch.randperm(len(tr),device='cuda')].split(384):
            pic=images(im[j]);pic=pic+torch.randn_like(pic[:,:,:1,:1])*.04
            p,u,h=net(pic,x[j]+.04*torch.randn_like(x[j]))
            e=fn.smooth_l1_loss(p[:,:,:21],y[j],reduction='none')
            act=e.mean((1,2))+e[:,:,3:6].mean((1,2))+.35*e[:,:,12:18].mean((1,2))
            cls=fn.binary_cross_entropy_with_logits(p[:,:,21:],flag[j],reduction='none')
            loss=act+.40*cls.mean((1,2))+.28*cls[:,:,1].mean(1)
            if c['goal']:
                near=(d[j]>=-80)&(d[j]<=8)
                aim=sum(fn.smooth_l1_loss(v[:,:3],local[j],reduction='none').mean(1) for v in (h,u))
                see=sum(fn.binary_cross_entropy_with_logits(v[:,3],contact[j],reduction='none') for v in (h,u))
                loss=loss+.55*near*aim+.20*see+.4*fn.smooth_l1_loss(h[:,4:],nextmove[j],reduction='none').mean(1)
            opt.zero_grad(set_to_none=True);(loss*weight[j]).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        if epoch%2==0:continue
        net.eval()
        with torch.inference_mode():
            p,u,h=[torch.cat(s) for s in zip(*[net(images(im[j]),x[j]) for j in va.split(384)])]
            pred=p[:,:,:21]*sy+my
            if c['relative']:pred[:,:,:18]+=prev[va,None]
            e=(pred[:,:,3:6]-a[va,:,3:6]).norm(dim=2)
            on=d[va].abs()<=20;approach=d[va]<-20
            near=float(e[on].mean());far=float(e[approach].mean())
            err=float(e.mean());fp=float((p[approach,0,22]>0).float().mean())
            hit=float((p[(d[va]>=0)&(d[va]<=8),0,22]>0).float().mean())
            goal=float(((u[on,:3]-local[va][on]).norm(dim=1)*.075).mean()) if c['goal'] else None
            score=err+near+far+.12*fp+.025*(1-hit)
            if score<best:
                best=score
                info=dict(config=c,index=i,epoch=epoch+1,train=802,dev=49,error=err,near=near,far=far,early=fp,hit=hit,goal=goal,objective=score)
                torch.save(dict(net=net.state_dict(),mx=mx,sx=sx,my=my.cpu(),sy=sy.cpu(),info=info),dest.with_suffix('.tmp'))
            if epoch%8==7:print(epoch+1,score,best,flush=True)
    assert best<1.
    dest.with_suffix('.tmp').replace(dest.with_suffix('.pt'))
    dest.with_suffix('.part').write_text(json.dumps(info,indent=2,allow_nan=False))
    dest.with_suffix('.part').replace(dest.with_suffix('.json'))
    print(info)
if __name__=='__main__':fit(int(os.environ['SLURM_ARRAY_TASK_ID']))

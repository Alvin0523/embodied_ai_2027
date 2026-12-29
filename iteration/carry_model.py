"""Carry the old part from its grasp to the packing box, learning motion and release from demonstrations."""
from landing_model import Landing,nn,F,torch,os,Path,json
R=Path('out/carry')

def config(k):
    return dict(seed=441+k%2,relative=k//2 in (1,3),plan=k>=4)

class Carry(nn.Module):
    def __init__(self):
        super().__init__()
        enc=Landing(False)
        self.rgb,self.local,self.lang=enc.rgb,enc.local,enc.lang
        self.state=nn.Sequential(nn.Linear(48,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.fuse=nn.Sequential(nn.Linear(320,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.goal=nn.Linear(192,9)
        self.act=nn.Sequential(nn.Linear(201,192),nn.SiLU(),nn.Linear(192,96))
    def forward(self,im,x):
        z=self.rgb(im).reshape(len(im),3,-1)
        views=[fn(z[:,j]) for j,fn in enumerate(self.local)]
        u=self.fuse(torch.cat(views+[self.lang(x[:,:384]),self.state(x[:,384:])],1))
        goal=self.goal(u)
        return self.act(torch.cat([u,goal],1)).reshape(len(x),4,24),goal

def train(k,event_study=False):
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    c=config(k)
    if event_study:
        from carry_events import settings,event_targets
        c=settings(k)
    torch.manual_seed(c['seed'])
    print('Training',c,torch.cuda.get_device_name())
    d=torch.load(R/'data.pt',map_location='cpu',weights_only=True)
    tr=torch.where(~d['dev'])[0];va=torch.where(d['dev'])[0]
    assert d['episode'][tr].unique().numel()==802 and d['episode'][va].unique().numel()==49
    assert not torch.isin(d['episode'][va],d['episode'][tr]).any()
    x=torch.cat([d[a] for a in ('vis','arm','prev','body')],1)
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.025)
    x=((x-mx)/sx).clamp(-5,5)
    a=d['target'].reshape(-1,4,4,23).mean(2)
    y=a[:,:,:21].clone()
    if c['relative']:y[:,:,:18]-=d['prev'][:,None]
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.008)
    rem=d['remaining'][:,None]-torch.arange(4)*4
    flags=torch.stack([a[:,:,21]<0,rem<=2,a[:,:,18:21].norm(dim=2)<.02],2).float()
    goal=d['goal']
    if c.get('event'):
        goal=event_targets(d)
    goal=(goal/goal[tr].std(0).clamp_min(.03)).clamp(-4,4)
    # Reduce influence of unusually long stalls and very brief re-grasps.
    dur=d['delta']+d['remaining']
    weight=torch.where((dur<100)|(dur>480),.15,1.)*torch.where(d['remaining']<26,1.6,1.)
    if c.get('descent'):
        weight*=torch.where((d['remaining']>=4)&(d['remaining']<=80),2.,1.)
        weight/=weight[tr].mean()
    im,x,t,flags,goal,weight,tr,va,my,sy,a,prev,rem=[v.cuda() for v in
       (d['im'],x,(y-my)/sy,flags,goal,weight,tr,va,my,sy,a,d['prev'],rem)]
    net=Carry().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01,fused=True)
    epochs=38
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00009)
    best=float('inf');dest=R/('events' if event_study else 'models')/str(k)
    assert not dest.with_suffix('.json').exists()
    for epoch in range(epochs):
        net.train()
        for i in tr[torch.randperm(len(tr),device='cuda')].split(512):
            imgs=im[i].float()/127.5-1
            pred,g=net(imgs+torch.randn_like(imgs[:,:,:1,:1])*.035,x[i]+torch.randn_like(x[i])*.025)
            err=F.smooth_l1_loss(pred[:,:,:21],t[i],reduction='none')
            action=err.mean((1,2))+err[:,:,3:6].mean((1,2))+.65*err[:,:,18:21].mean((1,2))
            cls=F.binary_cross_entropy_with_logits(pred[:,:,21:],flags[i],reduction='none').mean((1,2))
            aux=F.smooth_l1_loss(g,goal[i],reduction='none').mean(1)
            if c.get('event'):aux=aux*(rem[i,0]>0).float()
            loss=(weight[i]*(action+.5*cls+(.55 if c['plan'] else 0.)*aux)).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        sched.step()
        if epoch%2==0:continue
        net.eval()
        with torch.inference_mode():
            pred=torch.cat([net(im[i].float()/127.5-1,x[i])[0] for i in va.split(512)])
            yp=pred[:,:,:21]*sy+my
            if c['relative']:yp[:,:,:18]+=prev[va,None]
            diff=yp-a[va,:,:21]
            wrist=float(diff[:,:,3:6].norm(dim=2).mean())
            speed=float(diff[:,:,18:21].norm(dim=2).mean())
            prob=pred[:,:,22].sigmoid()
            fp=float((prob[rem[va]>12]>.5).float().mean())
            hit=float((prob[rem[va]<=0]>.5).float().mean())
            score=wrist+.1*speed+.08*(1-hit)+.8*fp
            if score<best:
                best=score
                info=dict(config=c,epoch=epoch+1,train=802,dev=49,windows=len(tr),dev_windows=len(va),wrist_m=wrist,velocity=speed,early_fraction=fp,release_recall=hit,objective=score)
                torch.save(dict(net=net.state_dict(),mx=mx,sx=sx,my=my.cpu(),sy=sy.cpu(),info=info),dest.with_suffix('.tmp'))
            if epoch%8==1:print(epoch+1,score,best)
    assert best<1.
    dest.with_suffix('.tmp').replace(dest.with_suffix('.pt'))
    dest.with_suffix('.part').write_text(json.dumps(info,indent=2,allow_nan=False))
    dest.with_suffix('.part').replace(dest.with_suffix('.json'))
    print('ready',info)
if __name__=='__main__':train(int(os.environ['SLURM_ARRAY_TASK_ID']))

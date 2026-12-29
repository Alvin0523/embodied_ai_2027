"""Joint reach-and-open policy with separate camera features and supervised image landmarks."""
from pathlib import Path
import torch,os,sys,json
from torch import nn
import torch.nn.functional as F
L=Path('out/landing')
def cfg(i,left=False):
    if left:return dict(seed=917+i%2,relative=False,inject=i>=4,weighted=(i//2)%2==1,left=True)
    return dict(seed=917+i%2,relative=i//2 in (1,3),inject=i//2 in (2,3))

def point_features(q):
    center=q.new_tensor([.50,.57,.23,.10,0.,0., .5,.5,0.,0., .5,.5,0.,0.])
    scale=q.new_tensor([.20,.10,.10,.06,.2,1., .2,.2,.3,1., .2,.2,.3,1.])
    mask=q[:,[5,9,13]]
    vis=mask[:,[0]*6+[1]*4+[2]*4]
    return ((q-center)/scale).clamp(-4,4)*vis,vis
class Landing(nn.Module):
    def __init__(self,inject):
        super().__init__()
        self.inject=inject
        # Grouped convolutions keep the two wrist paths and the head view separate.
        self.rgb=nn.Sequential(nn.Conv2d(3,36,5,2,2,groups=3),nn.GroupNorm(3,36),nn.SiLU(),
            nn.Conv2d(36,60,3,2,1,groups=3),nn.GroupNorm(3,60),nn.SiLU(),
            nn.Conv2d(60,72,3,2,1,groups=3),nn.GroupNorm(3,72),nn.SiLU(),
            nn.AvgPool2d(2))
        self.local=nn.ModuleList([nn.Sequential(nn.Linear(480,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,48)) for _ in range(3)])
        self.heads=nn.ModuleList([nn.Linear(48,n) for n in (6,4,4)])
        self.lang=nn.Sequential(nn.Linear(384,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,80))
        self.state=nn.Sequential(nn.Linear(18,96),nn.SiLU(),nn.Linear(96,80))
        self.fuse=nn.Sequential(nn.Linear(144+80+80+28,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.plan=nn.Linear(192,10)
        self.ctrl=nn.Sequential(nn.Linear(202,192),nn.SiLU(),nn.Linear(192,96))
    def forward(self,images,x,points):
        b=len(x)
        z=self.rgb(images).reshape(b,3,-1)
        views=[fn(z[:,i]) for i,fn in enumerate(self.local)]
        landmarks=torch.cat([fn(h) for fn,h in zip(self.heads,views)],1)
        q=points if self.inject else torch.zeros_like(points)
        h=self.fuse(torch.cat(views+[self.lang(x[:,:384]),self.state(x[:,384:]),landmarks,q],1))
        route=self.plan(h)
        y=self.ctrl(torch.cat([h,route],1)).reshape(b,4,24)
        return y,route,landmarks
def fit(name,k):
    lead=name=='land-left'
    motion=name=='land-motion'
    if motion:import open_motion
    conf=open_motion.config(k) if motion else cfg(k,lead);torch.manual_seed(conf['seed'])
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    print(conf,torch.cuda.get_device_name(),flush=True)
    d=torch.load(L/'combined.pt',weights_only=True,map_location='cpu')
    tr=torch.where(~d['dev'])[0];va=torch.where(d['dev'])[0]
    assert d['episode'][tr].unique().numel()==802 and d['episode'][va].unique().numel()==49
    assert not torch.isin(d['episode'][va],d['episode'][tr]).any()
    x=torch.cat([d['vis'],d['arm'],d['body']],1)
    if motion:
        x,contact_window=open_motion.table(d,x,point_features(d['points'])[0])
        contact_window=contact_window.float().cuda()
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.025)
    x=((x-mx)/sx).clamp(-5,5)
    if motion:x=open_motion.mask(x,conf['feedback'])
    a=d['target'].reshape(len(x),4,4,23).mean(2)
    y=a[:,:,:21].clone()
    if conf['relative']:y[:,:,:6]-=d['arm'][:,None]
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.03)
    target=(y-my)/sy
    flags=torch.cat([(a[:,:,21:]<0).float(),(a[:,:,18:21].norm(dim=2,keepdim=True)<.02).float()],2)
    p,vis=point_features(d['points'])
    # Auxiliary targets predict coordinated future base and hand displacements within a demonstration.
    ix=d['ix'];ep=d['episode'];key=ep*10000+ix
    assert (key[1:]>key[:-1]).all()
    j=torch.searchsorted(key,key+36).clamp_max(len(x)-1)
    valid=(key[j]==key+36)
    future=torch.cat([d['body'][j,:3]-d['body'][:,:3],a[j,0,:6]-d['arm']],1)
    scale=future[tr[valid[tr]]].std(0).clamp_min(.035)
    future[~valid]=0
    aim=torch.cat([future/scale,d['up'][:,None]],1)
    images=d['images'].cuda().float()/127.5-1
    tr,va,x,p,vis,target,flags,aim,valid,sy_gpu=[v.cuda() for v in (tr,va,x,p,vis,target,flags,aim,valid.float(),sy)]
    region=d['ix'][d['dev']].cuda()
    if lead:
        from landing_left import LeftFirst
        from landing_role import roles
        role,episodes=roles(d)
        role=torch.from_numpy(role[:,:1]).cuda()
        count=len(d['episode'][~d['dev']&(role[:,0].cpu()>0)].unique())
        print('Left-leading training demos',count,flush=True)
        assert count==104
        m=LeftFirst(conf['inject']).cuda()
    elif motion:m=open_motion.make_net(Landing).cuda()
    else:m=Landing(conf['inject']).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0014,weight_decay=.008,fused=True)
    epochs=32
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00012)
    best=999.;dest=L/'models'/f'{name}-{k}'
    assert not dest.with_suffix('.json').exists()
    for epoch in range(epochs):
        m.train()
        draw=tr
        if conf.get('weighted'):
            extra=tr[role[tr,0]>0]
            draw=torch.cat([tr,extra,extra])
        for b in draw[torch.randperm(len(draw),device='cuda')].split(256):
            im=images[b]*(1+.045*torch.randn(len(b),3,1,1,device='cuda'))
            u=x[b];u[:,384:]+=torch.randn_like(u[:,384:])*.08
            if motion:
                u=open_motion.mask(u,conf['feedback'])
                u[:,402:]*=(torch.rand(len(b),1,device='cuda')>.12)
            pts=p[b]*(torch.rand(len(b),1,device='cuda')>.18)
            pred,route,marks=m(im,u,pts,role[b]) if lead else m(im,u,pts)
            er=F.smooth_l1_loss(pred[:,:,:21],target[b],reduction='none')
            if motion and conf['contact']:
                weight=1+1.75*contact_window[b]
                er=er*(weight/weight.mean())[:,None,None]
            loss=er[:,:,:6].mean()+.38*er[:,:,6:18].mean()+1.24*er[:,:,18:].mean()
            loss+=.20*F.binary_cross_entropy_with_logits(pred[:,:,21:],flags[b])
            loss+=.25*(F.smooth_l1_loss(route[:,:9],aim[b,:9],reduction='none')*valid[b,None]).mean()
            loss+=.15*F.binary_cross_entropy_with_logits(route[:,9],aim[b,9])
            for l,r in [(0,5),(6,9),(10,13)]:
                err=F.smooth_l1_loss(marks[:,l:r],p[b,l:r],reduction='none').mean(1)
                mask=vis[b,r]
                loss+=.09*(err*mask).sum()/(mask.sum()+1)+.035*F.binary_cross_entropy_with_logits(marks[:,r],mask)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        schedule.step()
        m.eval()
        with torch.no_grad():
            res=[m(images[b],x[b],p[b],role[b]) if lead else m(images[b],x[b],p[b]) for b in va.split(256)]
            pred,route,marks=[torch.cat(z) for z in zip(*res)]
            diff=((pred[:,0,:21]-target[va,0])*sy_gpu)
            mm=diff[:,:6].reshape(-1,2,3).norm(dim=2)
            contact=region>=132
            left,right=mm[contact].mean(0).tolist()
            speed=float(diff[region<=156,18:20].norm(dim=1).mean())
            gate=float(((route[:,9]>0)!=aim[va,9].bool()).float().mean())
            score=left+right+speed*.75+gate*.03
            if score<best:
                best=score
                pixel=[]
                for i,step in [(0,5),(6,9),(10,13)]:
                    error=(marks[:,i:i+2]-p[va,i:i+2])*marks.new_tensor([32.,12. if i==0 else 24.])
                    pixel.append(float(error[vis[va,step]>0].norm(dim=1).median()))
                info=dict(config=conf,epoch=epoch+1,windows=len(tr),dev_windows=len(va),dev_left_m=left,dev_right_m=right,speed=speed,phase_error=gate,loss=score,weak_pixel_median=pixel)
                torch.save(dict(info=info,net=m.state_dict(),mx=mx,sx=sx,my=my,sy=sy),dest.with_suffix('.tmp'))
            if epoch%4==0:print(epoch+1,score,best,flush=True)
    assert best<1 and torch.isfinite(pred).all()
    dest.with_suffix('.tmp').replace(dest.with_suffix('.pt'))
    dest.with_suffix('.partial').write_text(json.dumps(info,indent=2,allow_nan=False));dest.with_suffix('.partial').replace(dest.with_suffix('.json'))
    print('ready',info,flush=True)
if __name__=='__main__':fit(sys.argv[1],int(os.environ['SLURM_ARRAY_TASK_ID']))

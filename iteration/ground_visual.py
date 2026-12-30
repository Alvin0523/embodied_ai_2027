"""RGB conditioned contact and motion. Goal labels are future wrist waypoints, not object truth."""
from ground_data import *
from geometry import fk,base,encode,decode
import torch
from torch import nn
from torch.nn import functional as F
def save(obj,path):
    tmp=path.with_suffix('.pending')
    torch.save(obj,tmp);tmp.replace(path)
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
def file(i):return ROOT/'views'/f'{i:03}.npz'
def batch(items):
    data=[]
    for i in items:
        with np.load(file(i)) as d:
            data.append({k:torch.from_numpy(d[k]) for k in ('images','y','phase','state','goal','ix')})
    return {k:torch.cat([v[k] for v in data]) for k in data[0]}
def pose(s):
    origin=fk(s.cpu().float())
    return torch.cat((origin[:,0,:,:3,3].flatten(1),origin[:,0,:,:2,:3].flatten(1)),1)
def scale(x):
    return x.permute(0,1,4,2,3).reshape(len(x),9,72,96).float()/127.5-1
class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(9,32),(32,48),(48,64),(64,96)]:
            layers.extend([nn.Conv2d(a,b,5 if a==9 else 3,2,2 if a==9 else 1),nn.GroupNorm(8,b),nn.SiLU()])
        self.vision=nn.Sequential(*layers,nn.Flatten(),nn.Linear(96*5*6,256),nn.SiLU())
        self.trunk=nn.Sequential(nn.Linear(256+18,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU())
        self.phase=nn.Linear(128,5)
        self.target=nn.Linear(128,6)
        self.drive=nn.Sequential(nn.Linear(139,128),nn.SiLU(),nn.Linear(128,16*3))
        self.grip=nn.Linear(139,32)
        for k,n in [('mp',18),('sp',18),('mg',6),('sg',6)]:self.register_buffer(k,torch.zeros(n))
    def forward(self,x,p):
        h=self.trunk(torch.cat((self.vision(x),((p-self.mp)/self.sp).clamp(-6,6)),1))
        ph=self.phase(h)
        goal=self.target(h)
        ctx=torch.cat([h,ph.softmax(1),goal],1)
        return self.drive(ctx).view(-1,16,3)*.3,self.grip(ctx).view(-1,16,2),ph,goal*self.sg+self.mg,ctx
def tensors(items):
    d=batch(items)
    d['p']=pose(d['state'])
    d['v']=base(d['y'])
    d['g']=(d['y'][:,:,14:16]<0).float()
    return {k:v.cuda() for k,v in d.items() if k not in ('state','y')}
@torch.no_grad()
def measure(m,d):
    m.eval()
    out=[m(scale(x),p) for x,p in zip(d['images'].split(128),d['p'].split(128))]
    v,g,ph,goal=[torch.cat([row[i] for row in out]) for i in range(4)]
    y=d['v']
    t=d['ix']<350
    def norm(a):return a[...,:2].norm(dim=-1)
    def err(a):return norm((a-y)[t]).mean()
    true=d['g'][:,:,1]>0
    right=g[:,:,1]>0
    return {k:round(float(v),5) for k,v in dict(approach_error=err(v),stationary_error=err(torch.zeros_like(y)),
        speed=norm(v[t]).mean(),demo_speed=norm(y[t]).mean(),phase_acc=(ph.argmax(1)==d['phase']).float().mean(),
        close_recall=right[true].float().mean(),open_recall=(~right[~true]).float().mean(),
        goal_mm=1000*(goal-d['goal']).reshape(-1,2,3).norm(dim=-1).mean(),
        mean_goal_mm=1000*(m.mg-d['goal']).reshape(-1,2,3).norm(dim=-1).mean()).items()}
def fit(seed):
    torch.manual_seed(seed)
    trids=[i for i in ids('train')[:192] if file(i).exists()]
    devids=[i for i in ids('dev')[:12] if file(i).exists()]
    print('episodes',len(trids),len(devids))
    assert len(trids)>=48 and len(devids)>=8
    tr=tensors(trids);dev=tensors(devids)
    m=Visual().cuda()
    for k,a,b in [('p',m.mp,m.sp),('goal',m.mg,m.sg)]:
        a.copy_(tr[k].mean(0));b.copy_(tr[k].std(0).clamp_min(.03))
    n=3600
    opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0005,total_steps=n,pct_start=.05)
    best=float('inf')
    for step in range(1,n+1):
        m.train()
        j=torch.randint(len(tr['p']),(80,),device='cuda')
        x=scale(tr['images'][j])
        x=x*(1+torch.randn(len(j),1,1,1,device='cuda')*.06)+torch.randn(len(j),1,1,1,device='cuda')*.05
        v,g,ph,goal,_=m(x,tr['p'][j])
        y=tr['v'][j]
        movement=1.+(y[...,:2].norm(dim=-1)>.12).float()
        loss=((v-y).square().sum(-1)*movement).mean()*18
        loss+=.4*F.cross_entropy(ph,tr['phase'][j])+F.binary_cross_entropy_with_logits(g,tr['g'][j])
        loss+=.3*F.smooth_l1_loss((goal-tr['goal'][j])/m.sg,torch.zeros_like(goal))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
        if step%300==0:
            d=measure(m,dev)
            cost=d['approach_error']+d['goal_mm']/2000+.08*(3-d['phase_acc']-d['close_recall']-d['open_recall'])
            print(step,d,flush=True)
            if cost<best:
                best=cost
                save(dict(model=m.state_dict(),metrics=d,step=step,seed=seed,train=trids,dev=devids),ROOT/'models'/f'vision-{seed}.pt')
    (ROOT/'models'/f'vision-{seed}.ready').write_text(str(best))
if __name__=='__main__':fit(int(sys.argv[1]))

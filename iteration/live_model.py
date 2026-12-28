"""Train a conditional flow decoder on frozen GR00T tokens. No simulator labels at inference."""
from pathlib import Path
import json,os,sys,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from geometry import fk,encode,decode,base,metrics
ROOT=Path('out/galbot-live')
OLD=Path(Path('pilot/lid-root').read_text().strip())/'after-77585/whole'
CK='pilot/batch-1798098725/checkpoints/001000/pretrained_model'
def torchload(p):return torch.load(p,map_location='cpu',weights_only=True)
def atomic(p,obj):
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(p)
def windows(a):
    end=len(a)-15
    idx=set(range(0,end,20))
    for t in np.flatnonzero(np.diff(a[:,15]<0))+1:
        if t<end:idx.update(range(max(0,t-16),min(end,t+17),4))
    return sorted(idx)
def labels(a,idx):
    # Labels describe right-hand contact cycles, not ground-truth subtask success.
    edges=np.flatnonzero(np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2)
    phase=np.zeros(len(a),dtype=np.int64)
    for j,(start,end) in enumerate([(s,e) for s,e in edges if e-s>=30][:3]):
        phase[start:end]=2*j+1
        phase[end:]=2*j+2
    ids=np.asarray(idx)
    return torch.from_numpy(phase[ids]),torch.tensor(a[np.minimum(ids+25,len(a)-1),7:10]).float()
def pack(i):
    import pyarrow.parquet as pq
    item=json.loads((ROOT/f'validated/{i:03}.json').read_text())
    assert item['split']!='test'
    file=next((Path(item['path'])/'data').rglob('*.parquet'))
    a=np.stack(pq.read_table(file,columns=['action']).column(0).to_numpy())
    idx=windows(a)
    source=(OLD/'features' if i<56 else ROOT/'features')/f'{i:02}.pt'
    d=torchload(source)
    assert len(idx)==len(d['first']) and torch.allclose(d['y'][:,0],torch.tensor(a[idx]).to(d['y']),atol=1e-6)
    phase,goal=labels(a,idx)
    return dict(tokens=d['first'].half(),origin=d['origin'].float(),y=d['y'].float(),phase=phase,
                goal=goal-d['origin'][:,0,1,:3,3].float())
def dataset(ids):
    # Allocate a single contiguous tensor per field. Discard unused cached layers immediately.
    import gc
    count=0
    pieces=[]
    for i in ids:
        d=pack(i)
        pieces.append(d)
        count+=len(d['tokens'])
    data={k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}
    del pieces
    gc.collect()
    print('Windows',count,'episodes',len(ids),flush=True)
    return data
def wheels(v):
    x,y,w=v.unbind(-1)
    return torch.stack((x-y-w,x+y+w,x+y-w,x-y+w),-1)
def features(d):
    z=encode(d['y'],d['origin'],'relative6')
    return torch.cat([z[...,:18],base(d['y'])],-1)
class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.phase=nn.Linear(192,7)
        self.goal=nn.Linear(192,3)
        self.events=nn.Linear(202,3)
        self.velocity=nn.Sequential(nn.Linear(224,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,21))
        for n,size in [('mx',1024),('sx',1024),('my',21),('sy',21)]:
            self.register_buffer(n,torch.zeros(size))
    def condition(self,x):
        c=self.context((x.float()-self.mx)/self.sx)
        summary=c.mean(1)
        phase=self.phase(summary)
        goal=self.goal(summary)
        extra=torch.cat([phase.softmax(-1),goal],-1)
        h=torch.cat([c,extra[:,None].expand(-1,c.shape[1],-1)],-1)
        return h,phase,goal,self.events(h)
    def vel(self,h,z,t):return self.velocity(torch.cat([h,z,t.expand_as(z[...,:1])],-1))
    @torch.no_grad()
    def infer(self,x,origin):
        h,_,_,ev=self.condition(x)
        z=h.new_zeros((*h.shape[:2],21))
        for step in range(4):
            z=z+self.vel(h,z,h.new_tensor(step/4))/4
        z=z*self.sy+self.my
        grip=torch.where(ev[...,:2]>0,-1.,1.)
        v=torch.where(ev[...,2:3]>0,0.,z[...,18:21])
        return decode(torch.cat((z[...,:18],grip,wheels(v)),-1),origin,'relative6')
def train(dest,cfg,device='cuda'):
    torch.manual_seed(cfg['seed'])
    train=dataset(cfg['train'])
    dev=dataset(cfg['dev'])
    net=Flow().to(device)
    flat=train['tokens'].flatten(0,1)
    sample=flat[::max(1,len(flat)//20000)].float()
    net.mx.copy_(sample.mean(0));net.sx.copy_(sample.std(0).clamp_min(1e-4))
    target=features(train)
    net.my.copy_(target.mean((0,1)));net.sy.copy_(target.std((0,1)).clamp_min(.001))
    y=train['y']
    close=y[...,14:16]<0
    hold=base(y).norm(dim=-1)<.02
    event=torch.cat((close,hold.unsqueeze(-1)),dim=-1).float()
    # Balance contact boundaries and early skills without removing later task examples.
    weights=torch.ones(len(y))+cfg['edge']*(close[:,0]!=close[:,-1]).any(-1).float()+cfg['approach']*(train['phase']<4).float()
    steps=cfg['steps']
    ix=torch.multinomial(weights,32*steps,replacement=True).reshape(steps,32)
    opt=torch.optim.AdamW(net.parameters(),lr=.00045)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00045,total_steps=steps,pct_start=.06)
    best=float('inf')
    for j,ids in enumerate(ix,1):
        h,p,g,e=net.condition(train['tokens'][ids].to(device))
        yy=(target[ids].to(device)-net.my)/net.sy
        n=torch.randn_like(yy)
        t=torch.rand(len(ids),1,1,device=device)
        vel=net.vel(h,(1-t)*n+t*yy,t)
        err=(vel-(yy-n)).square()
        evt=F.binary_cross_entropy_with_logits(e,event[ids].to(device),reduction='none')
        loss=err[...,:18].mean()+cfg['drive']*err[...,18:].mean()+cfg['grip']*evt[...,:2].mean()+cfg['brake']*evt[...,2].mean()
        loss=loss+.35*F.cross_entropy(p,train['phase'][ids].to(device))+.15*F.smooth_l1_loss(g,train['goal'][ids].to(device)*10)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if j%500==0 or j==steps:
            pred=torch.cat([net.infer(x.to(device),o.to(device)).cpu() for x,o in zip(dev['tokens'].split(256),dev['origin'].split(256))])
            val=metrics(pred,dev['y'])
            def balanced(a,b):
                return float(torch.stack([(a[b]).float().mean(),(~a[~b]).float().mean()]).mean()) if b.any() and (~b).any() else float((a==b).float().mean())
            val['grip_bal']=balanced(pred[...,15]<0,dev['y'][...,15]<0)
            val['hold_bal']=balanced(base(pred).norm(dim=-1)<.02,base(dev['y']).norm(dim=-1)<.02)
            cost=val['mean_mm']/50+val['deg']/20+val['xy']*5+2*(2-val['grip_bal']-val['hold_bal'])
            print('Step',j,'loss',round(loss.item(),5),'dev',round(cost,4),flush=True)
            if cost<best:
                best=cost
                torch.save(net.state_dict(),dest/'model.tmp')
                (dest/'model.tmp').replace(dest/'model.pt')
                atomic(dest/'fit.json',dict(step=j,cost=best,dev=val))
    return best
if __name__=='__main__':
    if sys.argv[1]=='test':
        torch.set_num_threads(3)
        dst=ROOT/'check';dst.mkdir(exist_ok=True)
        cfg=dict(train=[0,1],dev=[48],steps=20,seed=12,approach=1,edge=2,drive=1,brake=1,grip=1)
        train(dst,cfg,'cpu')
        m=Flow();m.load_state_dict(torchload(dst/'model.pt'))
        z=pack(1);a=m.infer(z['tokens'][:4],z['origin'][:4])
        assert a.shape==(4,16,20) and torch.isfinite(a).all()
        v=torch.randn(10,3);assert torch.allclose(base(torch.cat([torch.zeros(10,16),wheels(v)],-1)),v,atol=1e-6)
        print('PASS training, reload, flow inference, base conversion')

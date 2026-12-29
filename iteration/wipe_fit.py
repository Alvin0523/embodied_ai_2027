"""Wipe after measured pickup. Supervision comes exclusively from demonstrations."""
from wipe_data import *
import torch.nn as nn
from confirm_watch import atomic
import json
def inputs(x,v,t):
    return torch.cat([v,x,torch.stack([t/700.,(t/200.).clamp(0,1),torch.log1p(t/30.)],1)],1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.15),nn.Linear(192,96))
        self.arm=nn.Sequential(nn.Linear(41,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.mix=nn.Sequential(nn.Linear(192,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.10),nn.Linear(256,192),nn.SiLU(),nn.Linear(192,4*21))
    def forward(self,x):
        return self.mix(torch.cat([self.vis(x[:,:384]),self.arm(x[:,384:])],1)).reshape(-1,4,21)
def train(i):
    torch.manual_seed(934+i)
    torch.set_float32_matmul_precision('high')
    shards=[torch.load(p,map_location='cpu',weights_only=True) for p in sorted((W/'data').glob('??.pt'))]
    assert len(shards)==16
    d={k:torch.cat([v[k] for v in shards]) for k in shards[0]}
    tr,va=[torch.where(d['dev']==b)[0] for b in [False,True]]
    n=[len(d['ep'][q].unique()) for q in (tr,va)]
    assert n[0]>600 and n[1]>30 and not torch.isin(d['ep'][tr],d['ep'][va]).any()
    x=inputs(d['x'],d['vl'],d['age']);prev=d['x'][:,18:36]
    a=d['y'][:,:,:21].reshape(-1,4,4,21).mean(2)
    mode=i//2
    y=a.clone()
    if mode==0:y[:,:,:18]-=prev[:,None]
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.01)
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.008)
    # Train both transfer and contact, with additional sampling during the approach.
    weights=(1.+(d['age'][tr]<240).float()).float()
    x=((x-mx)/sx).clamp(-5,5);y=(y-my)/sy
    drift=(a[tr,:,:18]-prev[tr,None,:]).abs()
    cap=torch.quantile(drift.flatten(0,1),.985,dim=0).clamp_min(.001)
    norm=torch.quantile(a[tr,:,18:].abs().flatten(0,1),.995,dim=0)
    print(i,n,len(tr),len(va),cap,norm,flush=True)
    x,y,prev,a,tr,va,my,sy=[q.cuda() for q in (x,y,prev,a,tr,va,my,sy)]
    net=Net().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    seq=tr[torch.multinomial(weights,1800*256,replacement=True)].reshape(-1,256)
    best=float('inf');lossweight=torch.ones(21,device='cuda');lossweight[3:6]=2;lossweight[18:]=2.5
    for step,j in enumerate(seq,1):
        net.train();opt.zero_grad(set_to_none=True)
        err=nn.functional.smooth_l1_loss(net(x[j]),y[j],reduction='none',beta=.6)
        loss=(lossweight*err).mean();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if step%150:continue
        net.eval()
        with torch.inference_mode():
            b=net(x[va])*sy+my
            if mode==0:b[:,:,:18]+=prev[va,None]
            err=b-a[va]
            mm=1000*err[:,:,3:6].norm(dim=-1).mean().item()
            base_err=err[:,:,18:].norm(dim=-1).mean().item()
            loss=mm+100*base_err
            print(i,step,round(mm,2),round(base_err,4),flush=True)
            if loss<best:
                best=loss
                info=dict(model=i,mode=mode,step=step,train=n[0],dev=n[1],windows=len(tr),dev_windows=len(va),wrist_mm=mm,base_error=base_err)
                z=dict(net={k:q.cpu().clone() for k,q in net.state_dict().items()},info=info,mx=mx,sx=sx,my=my.cpu(),sy=sy.cpu(),cap=cap,vel=norm)
        if step in (900,1500):opt.param_groups[0]['lr']*=.35
    p=W/'models'/f'{i}.pt';torch.save(z,p.with_suffix('.tmp'));p.with_suffix('.tmp').replace(p)
    atomic(p.with_suffix('.json'),json.dumps(z['info'],indent=2));print(z['info'])
if __name__=='__main__':
    for i in range(int(sys.argv[1])*2,int(sys.argv[1])*2+2):train(i)

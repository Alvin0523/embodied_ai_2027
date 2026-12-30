"""Late skills from public sensor histories. Weak skill labels are auxiliary outputs only."""
from recheck_dagger import R,atomic,torch,sys,json
from torch import nn
from torch.nn import functional as F
from hashlib import sha256
class Late(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis=nn.Sequential(nn.Linear(384,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.state=nn.Sequential(nn.Linear(52,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.fused=nn.Sequential(nn.Linear(192,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.08),nn.Linear(256,192),nn.SiLU())
        self.head=nn.Linear(192,4*23);self.stage=nn.Linear(192,3)
    def forward(self,x):
        h=self.fused(torch.cat([self.vis(x[:,:384]),self.state(x[:,384:])],1))
        return self.head(h).view(-1,4,23),self.stage(h)
def main(k):
    seed=2727+k%2;relative=k>=2
    torch.manual_seed(seed)
    parts=[torch.load(R/'tail'/f'{i:02}.pt',weights_only=True) for i in range(12)]
    d={q:torch.cat([p[q] for p in parts]) for q in parts[0]}
    x=d['x'];a=d['y'].reshape(-1,4,4,23).mean(2);s=d['stage']
    tr,va=[torch.where(d['dev']==v)[0] for v in (False,True)]
    assert not torch.isin(d['ep'][va],d['ep'][tr]).any() and len(d['ep'][va].unique())>=25
    ref=x[:,402:420];a0=a[:,:,:21].clone()
    if relative:a0[:,:,:18]-=ref[:,None]
    target=(a[:,:,21:]<0).float()
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.008)
    my=a0[tr].mean((0,1));sy=a0[tr].std((0,1)).clamp_min(.01)
    xz=((x-mx)/sx).clamp(-5,5)
    y=(a0-my)/sy
    net=Late();opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.005)
    draws=tr[torch.randint(len(tr),(1450,192),generator=torch.Generator().manual_seed(seed+15))]
    for n,i in enumerate(draws):
        u,p=net(xz[i])
        loss=F.smooth_l1_loss(u[:,:,:21],y[i],beta=.35)+.14*F.binary_cross_entropy_with_logits(u[:,:,21:],target[i])+.05*F.cross_entropy(p,s[i])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if n in (930,1240):opt.param_groups[0]['lr']*=.3
    info=dict(seed=seed,relative=relative,train=len(d['ep'][tr].unique()),dev=len(d['ep'][va].unique()),draw=sha256(draws.numpy().tobytes()).hexdigest(),metrics={})
    with torch.inference_mode():
        net.eval();u,p=net(xz[va]);pred=u[:,:,:21]*sy+my
        if relative:pred[:,:,:18]+=ref[va,None]
        for j,tag in enumerate(['reach','carry','postrelease']):
            selected=s[va]==j
            def score(w):
                e=(w-a[va,:,:6])[selected].reshape(-1,4,2,3).norm(dim=-1)*1000
                return [round(float(v),3) for v in e.mean((0,1))]
            info['metrics'][tag]=dict(windows=int(selected.sum()),hold_mm=score(ref[va,None,:6]),wrist_mm=score(pred[:,:,:6]),base=float((pred[:,:,18:21]-a[va,:,18:21])[selected].norm(dim=-1).mean()),weak_stage_accuracy=float((p[selected].argmax(1)==j).float().mean()))
        actual=target[va,:,1].bool();out=u[:,:,22]>0
        changed=actual.ne(x[va,None,-1]<0)
        info.update(toggles=int(changed.sum()),toggle_recall=float((actual[changed]==out[changed]).float().mean()),spurious_toggle=float((actual[~changed]!=out[~changed]).float().mean()))
        assert torch.isfinite(pred).all()
    torch.save(dict(net=net.state_dict(),mx=mx,sx=sx,my=my,sy=sy,info=info),R/'models'/f'late-{k}.pt')
    atomic(R/'results'/f'late-{k}.json',json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main(int(sys.argv[1]))

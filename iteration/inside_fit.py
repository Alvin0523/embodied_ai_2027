"""Phase-conditioned lid to inside-part policy. Only camera and robot feedback at inference."""
from inside_data import torch,I
import json
from torch import nn
from torch.nn import functional as F
class Inside(nn.Module):
    def __init__(self):
        super().__init__()
        self.views=nn.ModuleList([nn.Sequential(nn.Linear(256,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,40)) for _ in range(3)])
        self.body=nn.Sequential(nn.Linear(30,96),nn.SiLU(),nn.Linear(96,80))
        self.core=nn.Sequential(nn.Linear(200,224),nn.SiLU(),nn.Linear(224,192),nn.SiLU())
        self.phase=nn.Linear(192,4)
        self.motion=nn.Sequential(nn.Linear(196,192),nn.SiLU(),nn.Linear(192,96))
    def forward(self,x):
        im=[m(x[:,i*256:(i+1)*256]) for i,m in enumerate(self.views)]
        h=self.core(torch.cat(im+[self.body(x[:,768:])],1))
        phase=self.phase(h)
        pred=self.motion(torch.cat([h,phase.softmax(-1)],1)).view(-1,4,24)
        return pred[:,:,:21],pred[:,:,21:],phase
def train(seed=219):
    torch.manual_seed(seed)
    d=torch.load(I/'cache.pt',weights_only=True)
    tr=(~d['dev']).nonzero().flatten()
    va=d['dev'].nonzero().flatten()
    assert not torch.isin(d['episode'][va].unique(),d['episode'][tr].unique()).any()
    xx=torch.cat([d['vis'],d['arm'],d['body']],1)
    mx=xx[tr].mean(0);sx=xx[tr].std(0).clamp_min(.02)
    x=((xx-mx)/sx).clamp(-5,5)
    y=d['target'].view(len(x),4,4,23).mean(2)
    motion=y[:,:,:21]
    my=motion[tr].mean((0,1));sy=motion[tr].std((0,1)).clamp_min(.035)
    scaled=(motion-my)/sy
    gates=torch.cat([(y[:,:,21:]<0).float(),(motion[:,:,18:21].norm(dim=-1,keepdim=True)<.02).float()],2)
    phase=d['phase']
    model=Inside()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    best=1.e9
    for epoch in range(26):
        model.train()
        for j in tr[torch.randperm(len(tr))].split(384):
            u=x[j].clone()
            u[:,768:]+=torch.randn_like(u[:,768:])*.09
            p,f,c=model(u)
            err=F.smooth_l1_loss(p,scaled[j],reduction='none')
            loss=err[:,:,:6].mean()+.35*err[:,:,6:18].mean()+.45*err[:,:,18:].mean()+.18*F.cross_entropy(c,phase[j])+.4*F.binary_cross_entropy_with_logits(f,gates[j])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            p,f,c=model(x[va])
            dp=((p*sy+my)-motion[va])[:,0,:6].view(-1,2,3).norm(dim=-1)
            lift=phase[va]==1; grasp=d['offset'][va].abs()<=16
            left=float(dp[lift,0].mean());right=float(dp[grasp,1].mean())
            bad=float(((f[:,0,1]>0)!=(gates[va,0,1]>0))[grasp].float().mean())
            premature=float((f[phase[va]<=1,0,1]>0).float().mean())
            acc=float((c.argmax(-1)==phase[va]).float().mean())
            metric=left+right+.1*bad+.5*premature+.05*(1-acc)
            info=dict(seed=seed,epoch=epoch+1,training=802,dev=49,windows=len(tr),left_lift_m=left,right_near_close_m=right,close_error=bad,early_close=premature,phase_accuracy=acc)
            if epoch%4==0:print(info,flush=True)
            if metric<best:
                best=metric
                z=dict(mx=mx,sx=sx,my=my,sy=sy,net=model.state_dict(),info=info)
                torch.save(z,I/'inside.pending')
    z=torch.load(I/'inside.pending',weights_only=True)
    model.load_state_dict(z['net'])
    assert all(torch.isfinite(a).all() for a in model(x[va]))
    (I/'inside.pending').replace(I/'inside.pt')
    (I/'ready.json').write_text(json.dumps(z['info'],indent=2))
    print('Ready',z['info'],flush=True)
if __name__=='__main__':train()

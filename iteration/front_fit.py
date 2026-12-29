"""Train an approach module on cached GR00T visual tokens and recent motion only."""
from front_data import D,torch,json
from torch import nn
import torch.nn.functional as F
class Front(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye=nn.Sequential(nn.Linear(384,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,48))
        self.pose=nn.Sequential(nn.Linear(18,64),nn.SiLU(),nn.Linear(64,64))
        self.out=nn.Sequential(nn.Linear(112,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,4*23+4))
    def forward(self,x):
        z=self.out(torch.cat([self.eye(x[:,:384]),self.pose(x[:,384:])],1))
        return z[:,:92].view(-1,4,23),z[:,92:95],z[:,-1]
def inputs(vis,arm,body):
    return torch.cat([vis,arm,body],1)
def train(calibration=False):
    out=D/('calibrated' if calibration else 'front')
    meta=D/('calibrated.json' if calibration else 'ready.json')
    torch.manual_seed(171)
    d=torch.load(D/'cache.pt',map_location='cpu',weights_only=True)
    if calibration:
        from calibrated_base import corrected_inputs
        d['body'],weights=corrected_inputs(d)
    tr=(~d['dev']).nonzero().flatten()
    va=d['dev'].nonzero().flatten()
    assert not torch.isin(d['episode'][va].unique(),d['episode'][tr].unique()).any()
    x=inputs(d['vis'],d['arm'],d['body'])
    # Regress 4 successive groups of 4 commands. Keep the first group near-term.
    y=d['target'].reshape(len(x),4,4,23).mean(2)
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.02)
    x=((x-mx)/sx).clamp(-5,5)
    my=y[tr].mean((0,1));sy=y[tr].std((0,1)).clamp_min(.05)
    my[-2:]=0.;sy[-2:]=1.
    yn=(y-my)/sy
    hand=d['handoff'];goal=d['goal']/.2
    model=Front()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=float('inf')
    for epoch in range(40):
        model.train()
        for j in tr[torch.randperm(len(tr))].split(256):
            u=x[j].clone()
            u[:,384:]+=torch.randn_like(u[:,384:])*.07
            p,g,h=model(u)
            err=F.smooth_l1_loss(p,yn[j],reduction='none')
            loss=err[:,:,:18].mean()+2*err[:,:,18:21].mean()+.3*err[:,:,21:].mean()+.6*F.smooth_l1_loss(g,goal[j])+.18*F.binary_cross_entropy_with_logits(h,hand[j])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            p,g,h=model(x[va])
            p=p*sy+my
            e=p-y[va]
            early=d['ix'][va]<156
            drive=e[early,0,18:20].norm(dim=-1).mean().item()
            wrist=e[:,0,:6].reshape(-1,3).norm(dim=-1).mean().item()
            look=(g-goal[va])[:,:2].norm(dim=-1).mean().item()*.2
            false=float(((h.sigmoid()>.65)&(hand[va]==0)).float().mean())
            metric=drive+2*wrist+look+.1*false
            info=dict(epoch=epoch+1,training=802,dev=49,windows=len(tr),seed=171,early_xy_m_s=drive,wrist_m=wrist,lookahead_m=look,early_handoff_fraction=false)
            if epoch%5==0:print(info,flush=True)
            if metric<best:
                best=metric
                z={'net':model.state_dict(),'mx':mx,'sx':sx,'my':my,'sy':sy,'info':info}
                if calibration:
                    info['calibration']='motion-v1'
                    z['correction']=weights
                torch.save(z,out.with_suffix('.pending'))
    model.load_state_dict(torch.load(out.with_suffix('.pending'),weights_only=True)['net'])
    z=torch.load(out.with_suffix('.pending'),weights_only=True)
    assert torch.isfinite(model(x[va])[0]).all()
    out.with_suffix('.pending').replace(out.with_suffix('.pt'))
    meta.write_text(json.dumps(z['info'],indent=2))
    print('Ready',z['info'],flush=True)
if __name__=='__main__':
    import sys
    train('--calibrated' in sys.argv)

"""Training-only auxiliary readout from causal t=0 flow tokens. No extra actor parameters."""
import torch
from torch import nn
from torch.nn import functional as F
from generalist_late_data import CLEAR,load
# Floor and lip gaps are related by a constant offset. Predict one vertical
# coordinate per body, plus four independent lateral-plane distances.
CHANNELS=(0,1,2,3,5,6,7,8,9,11)
class Auxiliary(nn.Module):
    def __init__(self):
        super().__init__()
        stats=load(CLEAR/'stats.pt')
        assert stats['leads']==(0,16,48,112,240) and stats['mean'].shape==stats['std'].shape==(5,12)
        self.register_buffer('center',stats['mean'][:,CHANNELS].float().clone())
        self.register_buffer('scale',stats['std'][:,CHANNELS].float().clamp_min(.04))
        # Scale motion by observed order of magnitude in each forecast interval.
        self.register_buffer('motion_scale',torch.tensor([[.10,.10,.10,.5,.12,.04,.5],[.20,.20,.20,.5,.12,.06,.5]]))
        self.project=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192),nn.SiLU(),nn.Linear(192,64))
    def forward(self,features):
        # Under inherited V6 flow training, [::2] is precisely t=0 with noise=0.
        # Other samples include noisy teacher commands and must be excluded.
        assert features.ndim==3 and features.shape[1:]==(16,1024)
        return self.project(features[::2].mean(1)).float()
    def targets(self,d):
        gap=(d['clearance'][::2][:,:,CHANNELS]-self.center)/self.scale
        motion=d['motion'][::2]/self.motion_scale
        return torch.cat([gap.flatten(1),motion.flatten(1)],1)
    def fit(self,pred,d):
        assert pred.shape==(len(d['clearance'])//2,64)
        truth=self.targets(d)
        diff=F.smooth_l1_loss(pred,truth,reduction='none')
        motion=diff[:,50:].reshape(-1,2,7)
        def mean(x,w):return (x*w).sum()/w.sum().clamp_min(1)
        clear=d['clearance_mask'][::2].float()*(1.+d['transfer_mask'][::2].float())
        held=d['motion_mask'][::2].float()
        near=d['surface_mask'][::2].float()
        # The scene targets are signed measured distances. No inequality cost
        # would be valid below the lip during a deliberate wipe.
        gc=mean(diff[:,:50].reshape(-1,5,10).mean(-1),clear)
        displacement=mean(motion[:,:,:3].mean(-1),held)
        jaw=mean(motion[:,:,5],held)
        duty=mean(motion[:,:,3],held)
        speed=mean(motion[:,:,4],near)
        slow=mean(motion[:,:,6],near)
        value=.45*gc+.15*displacement+.10*jaw+.10*duty+.12*speed+.08*slow
        log=torch.stack([value,gc,displacement,jaw,duty,speed,slow,clear.sum(),held.sum(),near.sum()]).detach()
        return value,log


"""Predict future hand goals in the current base frame from GR00T features.
The motion branch consumes predictions both at fit time and at inference.
Only pre-apex demonstration samples are eligible for the auxiliary loss.
"""
from inside_fit import Inside,torch,nn,F

class Intent(Inside):
    def __init__(self):
        super().__init__()
        self.goals=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,18))
        self.fusion=nn.Linear(18,192,bias=False)
    def forward(self,x,report=False):
        im=[m(x[:,i*256:(i+1)*256]) for i,m in enumerate(self.views)]
        h=self.core(torch.cat(im+[self.body(x[:,768:])],1))
        phase=self.phase(h)
        goals=self.goals(h)
        h=h+self.fusion(goals)*.25
        pred=self.motion(torch.cat([h,phase.softmax(-1)],1)).view(-1,4,24)
        outputs=(pred[:,:,:21],pred[:,:,21:],phase)
        return (*outputs,goals.view(-1,3,6)) if report else outputs

def rot(yaw):
    c,s=yaw.cos(),yaw.sin()
    return torch.stack([c,-s,s,c],-1).unflatten(-1,(2,2))

def targets(d,train):
    # Match exact ticks within each demonstration. No crossing into pickup.
    eid=d['episode'].long()
    ix=d['ix'].long()
    scale=int(ix.max())+100
    key=eid*scale+ix
    ordered,idx=key.sort()
    assert (ordered[1:]>ordered[:-1]).all()
    query=key[:,None]+torch.tensor([12,24,36])
    j=idx[torch.searchsorted(ordered,query).clamp_max(len(idx)-1)]
    valid=(key[j]==query)&(d['phase'][j]<2)&(d['offset'][j]<0)&(d['target'][j,0,22]>0)
    assert (eid[:,None].expand_as(j)[valid]==eid[j][valid]).all()
    pose=d['body'][:,:3]
    hand=d['target'][j,0,:6].reshape(-1,3,2,3).clone()
    world=hand[...,:2]@rot(pose[j,2]).transpose(-1,-2)+pose[j,:2].unsqueeze(-2)
    hand[...,:2]=(world-pose[:,None,None,:2])@rot(pose[:,None,2])
    delta=hand.flatten(2)-d['arm'][:,None,:6]
    assert torch.isfinite(delta).all()
    sample=delta[train][valid[train]]
    print('Supervised hand pairs',valid[train].sum(0).tolist(),flush=True)
    return (delta-sample.mean(0))/sample.std(0).clamp_min(.03),valid

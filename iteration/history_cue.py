"""Causal wrist-history experiment. Keep the action decoder and camera pipeline unchanged."""
from collections import deque
import torch
from torch import nn
from geometry import fk,base
LAGS=(8,20,32,40)
WIDTH=77+24+3+2
def signals(q,a):
    assert q.ndim==2 and a.ndim==2 and q.shape[1]==77
    vel=base(a) if a.shape[1]==20 else a[:,16:19]
    return torch.cat([q,fk(q)[:,0,:,:3,:].flatten(1),vel,a[:,14:16]],1)
def history(q,a,t):
    assert t.min()>=0 and t.max()<len(q)
    ix=torch.cat((t[:,None],(t[:,None]-torch.tensor(LAGS)).clamp_min(0)),1)
    u,j=ix.unique(return_inverse=True)
    prev=a[(u-1).clamp_min(0)].clone()
    prev[u==0]=0.
    s=signals(q[u],prev)[j]
    return (s[:,:1]-s[:,1:]).flatten(1).clamp(-2,2)
class Memory:
    def __init__(self):self.buf=deque(maxlen=11)
    def push(self,q,prev):
        assert len(q)==1
        self.buf.append(signals(q,prev))
        return torch.cat([self.buf[-1]-self.buf[max(0,len(self.buf)-1-lag//4)] for lag in LAGS],1).clamp(-2,2)
def add(ds):
    from ground_data import load
    ids=ds['episode'].cpu()
    t=ds['ix'].cpu()
    out=torch.zeros(len(t),WIDTH*len(LAGS))
    for ep in ids.unique().tolist():
        _,a,q=load(ep)
        sel=ids==ep
        q=torch.from_numpy(q)
        out[sel]=history(q,torch.from_numpy(a),t[sel])
        if not torch.allclose(fk(q[t[sel][:2]])[:,0,:,:3,3].flatten(1),ds['ctx'][sel.to(ds['ctx'].device)][:2,:6].cpu(),atol=1.e-5):raise ValueError('joint alignment')
    assert torch.isfinite(out).all() and not ds['ctx'][:,18:].any()
    ds['ctx']=torch.cat([ds['ctx'],out.to(ds['ctx'].device)],1)
class Cue(nn.Module):
    def __init__(self,current):
        super().__init__()
        self.current=current
        # Zero initial effect. No random draws that could desynchronize matched seeds.
        self.W=nn.Parameter(torch.zeros(6,WIDTH*len(LAGS),device=next(current.parameters()).device))
    def forward(self,x):
        cue=torch.nn.functional.linear(x[:,24:],self.W)
        return self.current(torch.cat([x[:,:18],cue],1))

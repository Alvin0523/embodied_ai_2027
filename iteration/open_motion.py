"""Causal opening history in the original robot and camera coordinate frames."""
from collections import deque
import torch
from torch import nn
def config(k):
    return dict(seed=1181+k%2,relative=k>=8,inject=True,feedback=bool((k//2)%2),contact=bool((k//4)%2),history=12)
def make_net(cls):
    m=cls(True)
    m.state[0]=nn.Linear(18+6+6+14+1,96)
    return m
def features(x,pts,old,oldpts,prev,seen):
    arm=x[:,384:390]
    extra=torch.cat([arm-old[:,384:390],prev-arm,oldpts,seen[:,None]],1)
    return torch.cat([x,extra*seen[:,None]],1)
def table(d,x,points):
    key=d['episode'].long()*10000+d['ix'].long()
    assert (key[1:]>key[:-1]).all()
    j=torch.searchsorted(key,key-12)
    valid=key[j]==key-12
    assert (d['episode'][j[valid]]==d['episode'][valid]).all()
    assert (d['ix'][j[valid]]+12==d['ix'][valid]).all()
    # j is 12 frames behind, so offset 11 is strictly before this observation.
    extra=features(x,points,x[j],points[j],d['target'][j,11,:6],valid.float())
    assert torch.isfinite(extra).all() and not extra[~valid,402:].any()
    ep=d['episode'].long();t=d['ix'].long()
    first=torch.full((int(ep.max())+1,),100000,dtype=torch.long)
    sel=d['up']>0
    first.scatter_reduce_(0,ep[sel],t[sel],'amin')
    delta=t-first[ep]
    # Increase weight through the transition to opening, including the final approach.
    contact=(delta>=-48)&(delta<=36)
    assert contact.sum()>1000
    return extra,contact
def mask(x,feedback):
    if not feedback:x[:,408:414]=0.
    return x
class History:
    def __init__(self):self.past=deque(maxlen=3)
    def update(self,x,points,actions):
        prev=actions[-1:,[0,1,2,7,8,9]] if len(actions) else x[:,384:390]
        old,q=self.past[0] if self.past else (x,points)
        z=features(x,points,old,q,prev,x.new_tensor([float(len(self.past)==3)]))
        self.past.append((x,points))
        return z

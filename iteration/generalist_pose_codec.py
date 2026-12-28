"""Relative wrist rotations and within-chunk wrist displacement coordinates.
The public previous command is never selected as an action. When no prior pose
exists, the measured pose defines the coordinate frame for the first query.
"""
import torch
from generalist_codec import _orthonormal_rows
from generalist_body import warp,unwarp
from geometry import mat,quat

def rot(x):
    return _orthonormal_rows(x.unflatten(-1,(2,2,3)))
def rows(r):
    return r[...,:2,:].flatten(-3)
def refs(x,prev):
    p=x[:,:6]
    r=rot(x[:,6:18])
    last=prev[:,:14].unflatten(-1,(2,7))
    q=last[...,3:7]
    has=q.square().sum(-1,keepdim=True)>0
    u=torch.where(has,last[...,:3],p.reshape(-1,2,3)).flatten(1)
    v=torch.where(has[...,None],mat(q),r)
    return p,r,u,v
def features(x,prev):
    p,r,u,v=refs(x,prev)
    return torch.cat((u-p,prev[:,14:16],rows(r.transpose(-1,-2)@v)),1)

def encode(y,x,prev,shift_pos,shift_rot):
    p,r,u,v=refs(x,prev)
    origin=u if shift_pos else p
    basis=v if shift_rot else r
    delta=torch.cat((y[:,:1,:6]-origin[:,None],y[:,1:,:6]-y[:,:-1,:6]),1)
    rel=basis[:,None].transpose(-1,-2)@rot(y[:,:,6:18])
    return torch.cat((delta,rows(rel),warp(y[:,:,18:21]),y[:,:,21:]),2)
def absolute(y,x,prev,shift_pos,shift_rot):
    p,r,u,v=refs(x,prev)
    origin=u if shift_pos else p
    basis=v if shift_rot else r
    xyz=y[:,:,:6].cumsum(1)+origin[:,None]
    ori=basis[:,None]@rot(y[:,:,6:18])
    return torch.cat((xyz,rows(ori),unwarp(y[:,:,18:21]),y[:,:,21:]),2)

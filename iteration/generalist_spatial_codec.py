"""One fixed frame per query for the full native 16-step trajectory.

All numerical transforms are invertible on physical actions. The reference is
the public measured wrist or last accepted wrist pose. Never a motion target.
"""
import torch
from generalist_pose_codec import refs,rot,rows
from generalist_body import warp,unwarp

def encode(y,x,prev,shift_pos,shift_rot,tool):
    p,r,u,v=refs(x,prev)
    origin=u if shift_pos else p
    basis=v if shift_rot else r
    diff=y[:,:,:6]-origin[:,None]
    if tool:
        diff=(basis[:,None].transpose(-1,-2)@diff.unflatten(-1,(2,3,1))).flatten(2)
    rel=basis[:,None].transpose(-1,-2)@rot(y[:,:,6:18])
    return torch.cat((diff,rows(rel),warp(y[:,:,18:21]),y[:,:,21:]),2)
def absolute(y,x,prev,shift_pos,shift_rot,tool):
    p,r,u,v=refs(x,prev)
    origin=u if shift_pos else p
    basis=v if shift_rot else r
    delta=y[:,:,:6]
    if tool:
        delta=(basis[:,None]@delta.unflatten(-1,(2,3,1))).flatten(2)
    xyz=origin[:,None]+delta
    ori=basis[:,None]@rot(y[:,:,6:18])
    return torch.cat((xyz,rows(ori),unwarp(y[:,:,18:21]),y[:,:,21:]),2)

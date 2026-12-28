"""Whole-chunk coordinate transforms and causal prior-action features.
No time index, simulator score or expert data is used in the inverse.
"""
from pathlib import Path
import torch
from generalist_displacements import as_delta,as_absolute
from generalist_data import ROOT
T=ROOT/'tracks-v1'
ST=T/'motion.pt'

def feedback(x,previous):
    # Public feedback contains xyzw quaternions. A missing command has no
    # quaternion and no valid prior pose; represent its features by zeros.
    available=previous[:,3:7].square().sum(-1,keepdim=True)>0
    xyz=torch.cat((previous[:,:3],previous[:,7:10]),-1)
    return torch.cat(((xyz-x[:,:6])*available,previous[:,14:16]),-1)

def encode(code,x,increments=True):
    delta=as_delta(code,x)
    if not increments:return delta
    return torch.cat((delta[:,:1],torch.cat((code[:,1:,:6]-code[:,:-1,:6],code[:,1:,6:]),-1)),1)

def absolute(code,x,increments=True):
    if not increments:return as_absolute(code,x)
    xyz=code[:,:,:6].cumsum(1)+x[:,None,:6]
    return torch.cat((xyz,code[:,:,6:]),-1)

def norm_for_horizon(stats,increments):
    mu=stats['mu'].expand(16,-1).clone()
    sd=stats['sd'].expand(16,-1).clone()
    if increments:
        mu[0,:6]=stats['m0']
        sd[0,:6]=stats['s0']
        mu[1:,:6]=stats['md']
        sd[1:,:6]=stats['sdiff']
    return mu,sd

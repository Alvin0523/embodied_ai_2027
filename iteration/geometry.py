"""Invertible GR00T target representations for the GalBot 20-channel interface."""
from pathlib import Path
import json, torch
import torch.nn.functional as F
defaults,chains=json.loads(Path(__file__).with_name('kinematics.json').read_text())
def fk(raw):
    raw=raw.double()
    q=raw+raw.new_tensor(defaults)
    wrists=[]
    for chain in chains:
        t=torch.eye(4,dtype=q.dtype,device=q.device)[None].repeat(len(q),1,1)
        for i,a,axis,b in chain:
            x,y,z=axis
            k=q.new_tensor([[0,-z,y],[z,0,-x],[-y,x,0]])
            r=torch.eye(4,dtype=q.dtype,device=q.device)[None].repeat(len(q),1,1)
            v=q[:,i,None,None]
            r[:,:3,:3]+=v.sin()*k+(1-v.cos())*(k@k)
            t=t@q.new_tensor(a)@r@q.new_tensor(b)
        wrists.append(t)
    return torch.stack(wrists,1).unsqueeze(1).float()
def mat(q):
    x,y,z,w=F.normalize(q,dim=-1).unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).unflatten(-1,(3,3))
def quat(m):
    # Select the best-conditioned of four equivalent xyzw reconstructions.
    a,b,c,d,e,f,g,h,i=m.flatten(-2).unbind(-1)
    candidates=torch.stack([1+a-e-i,b+d,c+g,h-f,
                            b+d,1-a+e-i,f+h,c-g,
                            c+g,f+h,1-a-e+i,d-b,
                            h-f,c-g,d-b,1+a+e+i],-1).unflatten(-1,(4,4))
    ix=candidates.diagonal(dim1=-2,dim2=-1).argmax(-1)
    return F.normalize(candidates.gather(-2,ix[...,None,None].expand(*ix.shape,1,4)).squeeze(-2),dim=-1)
def encode(a,origin,mode):
    if mode=='absolute':return a
    pose=a[...,:14].unflatten(-1,(2,7))
    xyz=pose[...,:3]
    rot=mat(pose[...,3:])
    if mode=='relative6':
        xyz=xyz-origin[...,:3,3]
        rot=origin[...,:3,:3].transpose(-1,-2)@rot
    return torch.cat((xyz.flatten(-2),rot[...,:2,:].flatten(-3),a[...,14:]),-1)
def decode(y,origin,mode):
    if mode=='absolute':
        p=y[...,:14].unflatten(-1,(2,7))
        return torch.cat((torch.cat((p[...,:3],F.normalize(p[...,3:],dim=-1)),dim=-1).flatten(-2),y[...,14:]),-1)
    xyz=y[...,:6].unflatten(-1,(2,3))
    u,v=y[...,6:18].unflatten(-1,(2,2,3)).unbind(-2)
    u=F.normalize(u,dim=-1)
    w=F.normalize(torch.linalg.cross(u,v),dim=-1)
    r=torch.stack([u,torch.linalg.cross(w,u),w],-2)
    if mode=='relative6':
        xyz=xyz+origin[...,:3,3]
        r=origin[...,:3,:3]@r
    return torch.cat((torch.cat((xyz,quat(r)),-1).flatten(-2),y[...,18:]),-1)
def base(a):
    return a[...,16:]@a.new_tensor([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
def metrics(p,y):
    assert p.shape==y.shape and torch.isfinite(p).all()
    a,b=[z[...,:14].unflatten(-1,(2,7)) for z in [p,y]]
    mm=1000*(a[...,:3]-b[...,:3]).norm(dim=-1)
    angle=(F.normalize(a[...,3:],dim=-1)*F.normalize(b[...,3:],dim=-1)).sum(-1).abs().clamp_max(1).acos().rad2deg()*2
    delta=base(p)-base(y)
    g=p[...,15]>=0
    h=y[...,15]>=0
    moving=base(y)[...,:2].norm(dim=-1)>.02
    xy=delta[...,:2].norm(dim=-1)
    results=dict(mean_mm=mm.mean(),p50_mm=mm.median(),p90_mm=mm.quantile(.9),deg=angle.mean(),
                 xy=xy.mean(),moving_xy=xy[moving].mean() if moving.any() else xy.mean(),
                 yaw=delta[...,2].abs().mean(),right_acc=(g==h).float().mean(),left_acc=((p[...,14]>=0)==(y[...,14]>=0)).float().mean(),
                 right_flips=(g[:,1:]!=g[:,:-1]).sum(1).float().mean(),
                 jump_mm=1000*a[...,:3].diff(dim=1).norm(dim=-1).median())
    return {k:round(float(v),5) for k,v in results.items()}

"""Pure coordinate transforms for one GR00T flow policy and the 20-D GalBot API.

The 24-D representation is invertible on physical actions. A unit quaternion
and its negative describe the same orientation. Mode 'raw20' is the identity
if exact quaternion signs or non-unit magnitudes are needed for an audit.
There are no sampling, motion, stage, clipping or control decisions here.
"""
import torch
import torch.nn.functional as F
from geometry import mat,quat,fk

CODE_DIM=24
ACTION_DIM=20
OBS_ACTION_DIM=19
HORIZON=16
CONTROL_HZ=50
MEDIA_HZ=30
FIELDS=('left.x','left.y','left.z','right.x','right.y','right.z',
        'left.r00','left.r01','left.r02','left.r10','left.r11','left.r12',
        'right.r00','right.r01','right.r02','right.r10','right.r11','right.r12',
        'vx','vy','wz','left.close','right.close','wheel.null')

def wheel_coordinates(wheels):
    """Reproduce the three server coordinates plus the omitted orthogonal axis."""
    a,b,c,d=wheels.unbind(-1)
    return torch.stack((a+b+c+d,-a+b+c-d,-a+b-c+d,a+b-c-d),-1)*.25

def wheel_commands(coords):
    vx,vy,wz,residual=coords.unbind(-1)
    return torch.stack((vx-vy-wz+residual,vx+vy+wz+residual,
                        vx+vy-wz-residual,vx-vy+wz-residual),-1)

def _float(x):
    if not x.is_floating_point():raise TypeError('Floating-point commands required')
    return x if x.dtype in (torch.float32,torch.float64) else x.float()

def _anchor(origin,ndim):
    if origin is None or origin.shape[-3:]!=(2,4,4):
        raise ValueError('relative6 requires measured root-frame transforms [...,2,4,4]')
    o=_float(origin)
    if o.ndim==ndim+1:o=o.unsqueeze(-4)
    if o.ndim!=ndim+2:raise ValueError('Pass one measured origin per sample or chunk')
    return o

def encode(actions,origin=None,mode='absolute6'):
    """Map [...,20] legacy actions to unnormalized [...,24] flow targets."""
    if actions.shape[-1]!=20:raise ValueError('Expected 20 legacy coordinates')
    if mode=='raw20':return actions
    if mode not in ('absolute6','relative6'):raise ValueError(mode)
    a=_float(actions)
    pose=a[...,:14].unflatten(-1,(2,7))
    xyz=pose[...,:3]
    rotation=mat(pose[...,3:])
    if mode=='relative6':
        o=_anchor(origin,a.ndim)
        xyz=xyz-o[...,:3,3]
        rotation=o[...,:3,:3].transpose(-1,-2)@rotation
    body=wheel_coordinates(a[...,16:20])
    return torch.cat((xyz.flatten(-2),rotation[...,:2,:].flatten(-3),
                      body[...,:3],-a[...,14:16],body[...,3:]),-1)

def _orthonormal_rows(two):
    # Complete a two-row representation to SO(3). The least aligned axis
    # supplies an orthogonal direction at a singular Gram-Schmidt input.
    a,b=two.unbind(-2)
    norm=a.norm(dim=-1,keepdim=True)
    x=torch.where(norm>1.e-7,a/norm.clamp_min(1.e-7),a.new_tensor([1.,0.,0.]))
    b=b-(x*b).sum(-1,keepdim=True)*x
    e=F.one_hot(x.abs().argmin(-1),3).to(a.dtype)
    b=torch.where(b.norm(dim=-1,keepdim=True)>1.e-7,b,e)
    z=F.normalize(torch.linalg.cross(x,b),dim=-1)
    return torch.stack((x,torch.linalg.cross(z,x),z),dim=-2)

def decode(code,origin=None,mode='absolute6'):
    """Map unnormalized flow outputs to legacy commands without output filters."""
    if mode=='raw20' and code.shape[-1]==20:return code
    if mode not in ('absolute6','relative6'):raise ValueError(mode)
    if code.shape[-1]!=CODE_DIM:raise ValueError('Pass exactly 24 unpadded flow channels')
    y=_float(code)
    xyz=y[...,:6].unflatten(-1,(2,3))
    r=_orthonormal_rows(y[...,6:18].unflatten(-1,(2,2,3)))
    if mode=='relative6':
        o=_anchor(origin,y.ndim)
        xyz=xyz+o[...,:3,3]
        r=o[...,:3,:3]@r
    pose=torch.cat((xyz,quat(r)),dim=-1).flatten(-2)
    wheels=wheel_commands(torch.cat((y[...,18:21],y[...,23:24]),dim=-1))
    return torch.cat((pose,-y[...,21:23],wheels),-1)

def accepted(actions):
    """The 19-D previous-action observation for a non-reset accepted 20-D step."""
    if actions.shape[-1]!=20:raise ValueError('Expected legacy 20-D action')
    a=_float(actions)
    pose=a[...,:14].unflatten(-1,(2,7))
    q=pose[...,3:]
    unit=(q.double()/q.double().norm(dim=-1,keepdim=True).clamp_min(1e-12)).to(q)
    return torch.cat((torch.cat((pose[...,:3],unit),dim=-1).flatten(-2),
                      a[...,14:16],wheel_coordinates(a[...,16:20])[...,:3]),-1)

def previous(actions,idx):
    """Train/serve parity for preceding feedback. Never read future rows on reset."""
    if actions.ndim!=2 or actions.shape[-1]!=ACTION_DIM:
        raise ValueError('Pass one complete episode of 20-D actions')
    idx=torch.as_tensor(idx,dtype=torch.long,device=actions.device)
    table=torch.cat((actions.new_zeros((1,OBS_ACTION_DIM)),accepted(actions)),dim=0)
    return table[idx]

def fit_stats(z):
    """Training-only affine transform. Avoid amplifying quantization on wheel.null."""
    x=_float(z).reshape(-1,CODE_DIM)
    mean=x.mean(0)
    scale=x.std(0,correction=0).clamp_min(.001)
    scale[23]=scale[23].clamp_min(1.)
    return mean,scale

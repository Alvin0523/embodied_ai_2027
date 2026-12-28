"""Robot pose features from public encoders and tool sensors, unrelated to task layout.
Quaternion observations are xyzw. The sensor frame and USD arm_link7 differ
by a fixed half-turn about the local X axis. No action values are transformed here.
"""
import torch
from geometry import mat,fk
from generalist_data import LAGS

def bilateral(q,p,r):
    assert q.shape==(len(q),77) and p.shape==(len(q),2,3) and r.shape==(len(q),2,4)
    link=fk(q)[:,0]
    rot=(mat(r)*q.new_tensor([1.,-1.,-1.]))@link[:,:,:3,:3].transpose(-1,-2)
    pos=p-(rot@link[:,:,:3,3:4]).squeeze(-1)
    return pos,rot

def reading(q,p,r,check=False):
    pos,rot=bilateral(q,p,r)
    heading=rot[:,:,:2,0]
    features=torch.cat((pos[:,:,:2].mean(1),heading.mean(1),p.flatten(1)),1)
    if check:return features,pos,rot
    return features

def history(x):
    assert x.shape[1:]==(len(LAGS)+1,10)
    return torch.cat([x[:,0],(x[:,:1]-x[:,1:]).flatten(1)],1)

def sequence(q,p,r,ix):
    index=(ix[:,None]-torch.tensor((0,)+LAGS)).clamp_min(0)
    rows,inv=index.unique(return_inverse=True)
    now,pos,rot=reading(q[rows],p[rows],r[rows],check=True)
    return history(now[inv]),rows,pos,rot

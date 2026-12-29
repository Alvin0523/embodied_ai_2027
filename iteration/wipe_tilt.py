"""Estimate a working direction from low sponge examples and pivot around the tip."""
import numpy as np,torch
from scipy.spatial.transform import Rotation
from pathlib import Path
dest=Path('out/recheck/tilt.npz')
def learn():
    with np.load('out/recheck/envelope.npz') as z:
        d=z['arr_4'];mask=(z['arr_1']==0)&(abs(d[:,0])<.30)&(abs(d[:,1])<.29)
        axes={}
        for key,s in [('left',1),('right',-1)]:
            use=mask&(s*d[:,1]>.10)&(np.linalg.norm(d[:,:2],axis=1)>.185)
            assert use.sum()>=100
            direction=np.median(z['arr_7'][use],0)
            assert direction[2]>.85
            axes[key]=direction/np.linalg.norm(direction)
            print(key,use.sum(),axes[key])
    np.savez(dest,**axes)
class Pivot:
    def __init__(self,zone):
        with np.load(dest) as z:self.axis=z[zone].copy()
    def update(self,ref,rotation,command,cap):
        u,v=rotation.numpy().reshape(2,3)
        r=np.array([u,v,np.cross(u,v)],float)
        direction=r[:,0]
        correction=np.cross(direction,self.axis)
        norm=np.linalg.norm(correction)
        if norm<1e-6:return rotation
        step=min(.018,np.arctan2(norm,direction@self.axis))
        following=Rotation.from_rotvec(correction*(step/norm)).as_matrix()@r
        shift=torch.as_tensor(.21*(following[:,0]-direction),dtype=command.dtype)
        delta=command[:,3:6]-ref[:,3:6]+shift
        if torch.any(delta.abs()>cap[3:6]+1.e-6):return rotation
        command[:,3:6]+=shift
        return torch.as_tensor(following[:2].flatten(),dtype=rotation.dtype)
if __name__=='__main__':learn()

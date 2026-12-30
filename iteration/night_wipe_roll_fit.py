"""Estimate the right-hand roll at low working positions, one vote per training episode."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('out/recheck/night-roll')


def fit():
    torch.set_num_threads(1)
    with np.load('out/recheck/envelope.npz') as z:
        delta=z['arr_4']
        keep=((z['arr_1']==0)&(abs(delta[:,0])<.30)&(abs(delta[:,1])<.29)
              &(delta[:,1]<-.10)&(np.linalg.norm(delta[:,:2],axis=1)>.185))
        episodes=z['arr_0'][keep]
    axis=np.load('out/recheck/tilt.npz')['right'].astype(float)
    axis/=np.linalg.norm(axis)
    lateral=np.cross(axis,[1.,0.,0.])
    lateral/=np.linalg.norm(lateral)
    tangent=np.cross(axis,lateral)
    votes={}
    for file in sorted(Path('out/wipe/data').glob('??.pt')):
        cache=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
        x=cache['x'].numpy()
        sel=(np.isin(cache['ep'].numpy(),episodes)&~cache['dev'].numpy()&
             (cache['age'].numpy()>140)&(x[:,5]<1.2)&(x[:,37]>1.)&(x[:,37]<1.665))
        rows=x[sel,12:18].reshape(-1,2,3)
        rot=np.concatenate([rows,np.cross(rows[:,0],rows[:,1])[:,None]],axis=1)
        ids=cache['ep'][sel].numpy()
        for ident in np.unique(ids):
            r=rot[ids==ident]
            matches=r[(r[:,:,0]@axis)>.90]
            if not len(matches):
                continue
            angles=np.arctan2(matches[:,:,1]@tangent,matches[:,:,1]@lateral)
            assert int(ident) not in votes
            votes[int(ident)]=float(np.median(angles))
    assert len(votes)>=90
    q=np.percentile(list(votes.values()),[10,25,50,75,90])
    target=(np.cos(q[2])*lateral+np.sin(q[2])*tangent)
    data=dict(eligible_train=len(episodes),usable_train=len(votes),axis=axis.tolist(),
              gripper_axis=target.tolist(),quantiles_rad=q.tolist(),episode_angles=votes)
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'fit.json').write_text(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if k!='episode_angles'})


if __name__=='__main__':
    fit()

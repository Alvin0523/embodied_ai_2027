"""Cache nonsealed wrist-camera views and demonstrate where the next right grasp goes.

The target is an inferred late replacement contact in the existing train/dev
manifest. It is weak supervision. No privileged body pose or points are read.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import cv2
import av
from scipy.spatial.transform import Rotation as Rot

from ground_data import load,record,velocity
from tray_geometry import arms,transform

O=Path('out/recheck/intent-replace')
S=O/'cache'
TIMES=np.array([-42,-30,-21,-15,-9,-6,-3,0])
CAM='right_hand_camera_rgb'
cv2.setNumThreads(1)


def images(path,ticks,fps):
    out=[]
    with av.open(str(path)) as v:
        s=v.streams.video[0]
        s.thread_count=1
        v.seek(int(ticks[0]/(fps*s.time_base)),stream=s,backward=True)
        for f in v.decode(video=0):
            i=round(f.pts*s.time_base*fps)
            if i==ticks[len(out)]:
                out.append(cv2.resize(f.to_ndarray(format='gray'),(128,96),interpolation=cv2.INTER_AREA))
                if len(out)==len(ticks):
                    break
    assert len(out)==len(ticks),(path,len(out))
    return np.stack(out)


def sample(item):
    ep,dev,i,j,role=item
    assert record(ep)['split']==('dev' if dev else 'train')
    dst=S/f'{role}{ep:03d}.npz'
    if dst.exists():
        return
    if role:
        with np.load('out/finish/cache/%03d.npz'%ep) as row:
            assert int(row['episode'])==ep and bool(row['dev'])==dev
            i,j=(int(row[k]) for k in ('gr' if role=='old' else 'uv'))
    root,a,q=load(ep)
    assert a[i-1,15]>0 and a[i,15]<0 and a[j-1,15]<0 and a[j,15]>0
    ix=i+TIMES
    path=next((root/'videos'/('observation.images.'+CAM)).rglob('*.mp4'))
    im=images(path,ix,30)
    wrist=np.stack([transform(q[k],arms[1]) for k in ix])
    # Integrate wheel commands only for predicting future contact labels.
    # No future input is passed into the model.
    v=velocity(a[ix[0]:i]).astype(float)
    yaw=np.r_[0,np.cumsum(v[:,2])*.02]
    rb=Rot.from_rotvec(yaw[:,None]*np.array([0.,0.,1.])).as_matrix()
    step=np.einsum('tij,tj->ti',rb[:-1,:,:2],v[:,:2])*.02
    shift=np.vstack((np.zeros(3),np.cumsum(step,axis=0)))[ix-ix[0]]
    rb=rb[ix-ix[0]]
    tip=wrist[:,:3,3]-.21*wrist[:,:3,0]
    # Desired tip at closure, expressed in the current base.
    external=np.einsum('tij,tj->ti',rb,tip)+shift
    delta=np.einsum('tji,tj->ti',rb,external[-1]-external)
    desired=np.einsum('tji,jk->tik',rb,rb[-1]@wrist[-1,:3,:3])
    assert np.linalg.norm(delta[-1])<1e-6
    # Only previous commands and previous gripper measurement in observation features.
    prev=a[ix-1]
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ep=ep,dev=dev,close=i,release=j,im=im,wrist=wrist,tip=tip,
                        previous=prev,open=q[ix-1,69],delta=delta,desired=desired,shift=shift)
    tmp.replace(dst)


def items():
    import torch
    torch.set_num_threads(1)
    rows=torch.load('out/recheck/frontier-late/geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
    train=[(r['ep'],False,r['i'],r['j']) for r in rows if not r['dev']]
    dev=[(r['ep'],True,r['i'],r['j']) for r in rows if r['dev']]
    assert len(train)==686 and len(dev)==44
    # Interleave across episode IDs for checkpoints during preparation.
    order=np.random.default_rng(831).permutation(len(train))
    return [(*r,role) for role in ('','old','sponge') for r in dev+[train[j] for j in order]]


if __name__=='__main__':
    S.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    with ThreadPoolExecutor(4) as workers:
        for n,_ in enumerate(workers.map(sample,items()),1):
            if n%20==0:
                print(n,round(time.monotonic()-t0,2),flush=True)


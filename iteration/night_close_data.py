"""Train/dev data for a post-install side transition. No simulated task inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
import cv2
from ground_data import load,record,velocity,CAMS
from geometry import fk
from intent_replace_cache import images

OUT=Path('out/recheck/night-close')
STROKE=np.array([-45,-32,-24,-16,-8,0,12,24,36])
ROUTE=np.linspace(0,1,25)
torch.set_num_threads(1)
cv2.setNumThreads(1)


def samples(row):
    ep,dev,j=row
    assert record(ep)['split']==('dev' if dev else 'train')
    root,a,q=load(ep)
    assert a[j-1,15]<0 and a[j,15]>0
    # Weak terminal press clock shared with the prior training-only fit.
    # The target is the approach 45 frames BEFORE the final left trough.
    begin,end=len(a)-148,len(a)-64
    assert 0<j<begin
    h=fk(torch.as_tensor(q[j:]))[:,0].numpy()
    tip=h[:,:,:3,3]-.21*h[:,:,:3,0]
    trough=begin-j+int(np.argmin(tip[begin-j:end-j,0,2]))
    stop=trough+STROKE[0]
    assert stop>60
    ticks=np.r_[np.rint(stop*ROUTE).astype(int),trough+STROKE]
    # Use the repository's legacy command integral, a relative displacement
    # proxy. Demonstrations lack world EEF so time alignment needs live checks.
    v=velocity(a[j:j+trough+36]).astype(float)
    yaw=np.r_[0.,np.cumsum(v[:,2])*.02]
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    d=np.c_[c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]]*.02
    xy=np.vstack((np.zeros(2),np.cumsum(d,axis=0)))
    pose=np.column_stack((xy,yaw))[ticks]
    path=next((root/'videos'/('observation.images.'+CAMS[0])).rglob('*.mp4'))
    it=np.array([0,stop//3,stop,stop+20])
    gray=images(path,it+j,30)
    # Terminal-command frame and prior pose are observation targets only.
    return dict(ep=ep,dev=dev,release=j,frames=stop,pose=pose,tip=tip[ticks],
                rot=h[ticks,:,:3,:3],gray=gray,initial_q=q[j],
                movement=np.percentile(abs(v),95,axis=0),
                max_velocity=np.max(abs(v),axis=0))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=torch.load('out/recheck/frontier-late/geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
    keys=[(r['ep'],r['dev'],r['j']) for r in rows]
    out=[]
    with ThreadPoolExecutor(4) as workers:
        for n,value in enumerate(workers.map(samples,keys)):
            out.append(value)
            if n%100==0:print('examples',n,flush=True)
    data={k:np.stack([r[k] for r in out]) for k in out[0]}
    assert len(out)==730 and data['dev'].sum()==44 and len(np.unique(data['ep']))==730
    np.savez(OUT/'side-data.npz',**data)


if __name__=='__main__':
    main()


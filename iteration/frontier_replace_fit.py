"""Train-only calibration of the occupied-tray cue for an isolated reach probe."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from rim_anchor import aligned, match, world, camera, rectify
from tray_geometry import arms, transform

cv2.setNumThreads(1)
OUT=Path('out/recheck/frontier-replace')
TPL=np.load('out/finish/occupied.npy')


def tray(rgb,q):
    img=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
    info=aligned(rectify(img,camera(q)))
    if info is None:
        return None
    o,u,v,arr=info
    # The legacy matcher adds 230 pixels to project the *packing* tray.
    # Undo it here to recover the visually occupied replacement tray instead.
    x,y,conf=match(arr,TPL)
    center=world(o+u*(x-230)+v*y)
    yaw=-np.arctan2(u[1],u[0])
    return center,float(yaw),float(conf)


def frame(path,tick):
    with av.open(str(path)) as video:
        stream=video.streams.video[0]
        stream.thread_count=1
        video.seek(int(tick/(30*stream.time_base)),stream=stream,backward=True)
        for f in video.decode(video=0):
            i=round(float(f.pts*stream.time_base)*30)
            if i==tick:
                return f.to_ndarray(format='rgb24')
            if i>tick:
                break
    raise ValueError(f'Missing demonstration frame {tick}')


def sample(key):
    from ground_data import load,record
    ep,t=key
    assert record(ep)['split']=='train'
    root,a,q=load(ep)
    assert a[t-1,15]>0 and a[t,15]<0
    p=next((root/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4'))
    rgb=frame(p,t)
    detection=tray(rgb,q[t])
    if detection is None:
        return None
    xy,yaw,conf=detection
    pose=transform(q[t],arms[1])
    tip=pose[:3,3]-.21*pose[:3,0]
    dist=np.linalg.norm(tip[:2]-xy)
    table=Rot.from_rotvec([0.,0.,yaw]).as_matrix()
    offset=table.T@(pose[:3,3]-np.r_[xy,0.])
    bias=table.T@(a[t-1,7:10]-pose[:3,3])
    rotation=table.T@Rot.from_quat(a[t-1,10:14]).as_matrix()
    lift=float(a[t:t+90,9].max()-a[t-1,9])
    return dict(id=ep,score=conf,error=dist,xy=xy,offset=offset,rotation=rotation,bias=bias,lift=lift)


def calibrate():
    import torch
    rows=torch.load('out/recheck/frontier-late/grip-windows.pt',map_location='cpu',weights_only=True,mmap=True)
    keys=[(r['ep'],r['i']) for r in rows if not r['dev']][1::5]
    assert len(keys)>=100
    with ThreadPoolExecutor(3) as pool:
        samples=[s for s in pool.map(sample,keys) if s is not None]
    print('total,visible',len(keys),len(samples))
    correct=[s for s in samples if s['error']<.095]
    print('accepted',len(correct),'conf',np.percentile([s['score'] for s in samples],[10,50,90]),
          'horizontal error',np.percentile([s['error'] for s in samples],[10,50,90]))
    assert len(correct)>=10
    data={k:np.stack([r[k] for r in correct]) for k in correct[0]}
    for k in ('offset','bias','xy','lift'):
        print(k,np.round(np.percentile(data[k],[10,50,90],axis=0),4))
    rot=Rot.from_matrix(data['rotation'])
    mean=rot.mean()
    pose=np.median(data['offset'],axis=0)
    distance=np.linalg.norm(data['offset'][:,:2]-pose[:2],axis=1)
    print('relative rotation p50,p90',np.degrees(np.percentile((mean.inv()*rot).magnitude(),[50,90])))
    print('release contact xyz residual median',np.median(distance))
    result=dict(samples=len(keys),accepted=len(correct),fit_ids=data['id'].tolist(),
                offset=pose.tolist(),bias=np.median(data['bias'],axis=0).tolist(),
                rotation=mean.as_quat().tolist(),work=np.median(data['xy'],axis=0).tolist(),
                lift=float(np.median(data['lift'])),xy_error_median=float(np.median(distance)))
    print(result)
    return result


if __name__=='__main__':
    calibrate()

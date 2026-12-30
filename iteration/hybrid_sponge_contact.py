"""Estimate public overhead registration and grasp geometry from measured TRAIN examples."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import cv2,numpy as np
from scipy.spatial.transform import Rotation as R
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
from sponge_follow import detect
from tray_geometry import camera,plane,pixels
from g1_world_codec import observe
ROOT=Path('out/recheck/hybrid-sponge')

def one(i):
    f=Path(f'out/finish/seated/{i:03}.npz')
    if not f.exists():return
    path,m,src=ds.source(i,verify=False)
    if src['reduced']:return
    assert src==index[i]['source'] and index[i]['split']=='train'
    with np.load(f) as z:
        assert int(z['ep'])==i and not bool(z['dev'])
        im,q,h=[z[k] for k in ['im','raw','grip_q']]
    det=detect(im,q)
    if not det:return
    with h5py.File(path,'r')as g:
        d=g['data/demo_0']
        qq=d['obs/joint_pos'][()]
        a,b=[np.flatnonzero(np.max(abs(qq-v),axis=1)<1.e-6)for v in (q,h)]
        if len(a)!=1 or len(b)!=1 or b[0]<=a[0]:return
        j=np.array([a[0],b[0],b[0]+30])
        if j[-1]>=len(qq):return
        p,r=[d[k][j] for k in ('obs/eef_pos','obs/eef_quat')]
        o=d['states/rigid_object/spongebody/root_pose'][j-1]
        act=d['actions'][j]
    if o[2,2]-o[1,2]<.03:return
    state,B=observe(qq[j],p,r)
    c=B[0]@camera(q)
    raw=det[0]
    v=pixels(camera(q),np.r_[raw,.79])
    corr=plane(c,v,.76505679)
    target=o[0,:3]
    err=((B[0]@np.r_[raw,.79,1])[:2]-target[:2])*1000
    diff=(corr-target[:2])*1000
    camera_heading=np.arctan2(B[0,1,0],B[0,0,0])
    rot=R.from_quat(o[0,3:]).as_matrix()
    angle=np.arctan2(rot[1,0],rot[0,0])
    yaw=det[1]+camera_heading
    delta=(yaw-angle+np.pi/2)%np.pi-np.pi/2
    w=R.from_quat(r[1,1]).as_matrix()*[1,-1,-1]
    cmd=B[1,:3,:3]@R.from_quat(act[1,10:14]).as_matrix()
    cp=B[1,:3,:3]@act[1,7:10]+B[1,:3,3]
    ld=w.T@(o[1,:3]-p[1,1])
    ld2=cmd.T@(o[1,:3]-cp)
    line=(R.from_euler('z',-angle).as_matrix()@w)
    return np.r_[i,*err,*diff,np.degrees(delta),*ld,*ld2,target[2],np.linalg.norm(o[0,:3]-o[1,:3]),line.ravel()]
if __name__=='__main__':
    cv2.setNumThreads(1)
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sha(INDEX)==LOCK
    index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
    with ThreadPoolExecutor(max_workers=3)as pool:
        vals=[v for v in pool.map(one,index)if v is not None]
    print('TRAIN support',len(vals))
    data=np.stack(vals);np.save(ROOT/'TRAIN-contact.npy',data)
    print('stats',np.percentile(data[:,1:14],[10,50,90],axis=0).round(4))
    print('radial',np.percentile(np.stack([np.linalg.norm(data[:,1:3],axis=1),np.linalg.norm(data[:,3:5],axis=1)]),[10,50,90],axis=1).round(2))
    print('orientation',np.percentile(data[:,14:].reshape(-1,3,3),[10,50,90],axis=0).round(3))

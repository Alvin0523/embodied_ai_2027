"""Physical calibration windows. Only source-pinned TRAIN episodes, no score labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import cv2
import numpy as np
from hybrid_floor_compare import arm,rot,observe
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
DEST=Path('/tmp/galbot-hybrid-floor-public-train.npz')

def one(i):
    p=Path(f'out/finish/cache/{i:03}.npz')
    if not p.exists():return
    path,m,src=ds.source(i,verify=False)
    if src['reduced']:return
    assert src==index[i]['source'] and index[i]['split']=='train'
    with np.load(p)as z:
        assert int(z['episode'])==i and not bool(z['dev'])
        g,u,v,r=[int(z[k])for k in ('g','u','v','r')]
        raw=z['raw'][np.flatnonzero(z['ix']==r)[0]]
    if v-u<300:return
    with h5py.File(path,'r')as f:
        d=f['data/demo_0']
        q=d['obs/joint_pos'][()]
        t=np.flatnonzero(np.max(abs(q-raw),axis=1)<1.e-6)
        if len(t)!=1:return
        offset=int(t[0]-r)
        if offset not in (0,8,9):return
        g,u,v=g+offset,u+offset,min(len(q),v+offset)
        a=d['actions'][()]
        assert a[u-1,15]>0 and a[u,15]<0
        ref=d['states/rigid_object/Chamber002/root_pose'][25,:3]
        poses=d['states/rigid_object/spongebody/root_pose'][u-1:v-1]
        rr=poses[:,:3]-ref
        h=rr[:,2]+.183
        fresh=(q[u:v,69]>.85)&(q[u:v,69]<1.665)
        inside=(abs(rr[:,0])<.28)&(abs(rr[:,1])<.28)
        near=(h>-.01)&(h<.075)&inside&fresh
        if near.sum()<8:return
        # A proximity proxy, not a simulator contact or score. Prefer the
        # earliest sustained, low and interior portion of the lifted sponge.
        count=np.convolve(near.astype(int),np.ones(25),mode='valid')
        if count.max()<20:return
        k=np.flatnonzero(count>=20)[0]
        choice=np.where(near[k:k+40])[0]+k
        j=choice[np.argmin(h[choice])]
        if j<130:return
        # Low point over that first interval, plus the approach on either side.
        ix=np.r_[g,u,u+40,u+j-120,u+j-80,u+j-40,u+j-16,u+j]
        p,r=[d[x][()][ix]for x in ('obs/eef_pos','obs/eef_quat')]
        sponge=d['states/rigid_object/spongebody/root_pose'][()][ix-1]
    q=q[ix]
    _,B=observe(q,p,r)
    w=rot(r[:,1])
    joints=arm(q,B)
    assert np.max(np.linalg.norm(joints[64]-p[:,1],axis=1))<.001
    return dict(id=i,ref=ref,ix=ix,tip=p[:,1]-.21*w[:,:,0],wrist=p[:,1],sponge=sponge,
                R=w,base=B,elbow=joints[56],shoulder=joints[51],jaw=q[:,69],q=q,prev=a[ix-1,7:14])


if __name__=='__main__':
    cv2.setNumThreads(1)
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sha(INDEX)==LOCK
    index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
    with ThreadPoolExecutor(max_workers=3)as pool:
        vals=[r for r in pool.map(one,index)if r is not None]
    np.savez(DEST,**{k:np.stack([v[k]for v in vals])for k in vals[0]})
    print('sustained interior train',len(vals),'of',len(index))

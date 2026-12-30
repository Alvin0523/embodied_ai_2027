"""Measured TRAIN metallic disk silhouettes. Predictors have no access to outcomes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, json
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
from g1_world_codec import observe
from tray_geometry import camera,plane,pixels,locate,rectify,screen,world
from night_chain_angle_policy import rotated,desk
from rim_anchor import OtherTray
from night_chain_geometry import ring
D=Path("out/recheck/hybrid-sponge")
A=np.arange(180)*np.pi/90
RAD=np.arange(15,96)/350.
XY=np.stack((np.cos(A),np.sin(A)),axis=1)[:,None,:]*RAD[None,:,None]
def one(i):
    fn=Path(f'out/finish/seated/{i:03}.npz')
    if not fn.exists():return
    path,m,src=ds.source(i,verify=False)
    if src['reduced']:return
    assert src==index[i]['source'] and index[i]['split']=='train'
    with np.load(fn)as z:
        assert int(z['ep'])==i and not bool(z['dev'])
        q,rgb=z['raw'],z['im']
    with h5py.File(path,'r')as f:
        d=f['data/demo_0']
        a=np.flatnonzero(np.max(abs(d['obs/joint_pos'][()]-q),axis=1)<1.e-6)
        if len(a)!=1 or a[0]<1:return
        j=a[0]
        p,r=[d[k][j]for k in ('obs/eef_pos','obs/eef_quat')]
        obj=d['states/rigid_object/Chamber002/root_pose'][j-1]
    state,b=observe(q,p,r)
    cam=b@camera(q)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    raw=[]
    for height in np.arange(-.02,.09,.01):
        coords=np.dstack((XY+obj[:2],np.full(XY.shape[:2],obj[2]+height)))
        rect=cv2.remap(gray,pixels(cam,coords).astype('f'),None,cv2.INTER_LINEAR)
        # Angular coherence of radial edges. Whiten low-contrast reflections.
        g=np.gradient(rect,axis=1)
        raw.append(np.mean((abs(g)>3).astype(float),axis=0))
    center=locate(rectify(rgb,camera(q)),True)
    if center is None:err=[np.nan,np.nan]
    else:err=1000*((b@np.r_[center[0],.79,1])[:2]-obj[:2])
    return np.r_[i,obj,*err],np.stack(raw)
if __name__=='__main__':
    cv2.setNumThreads(1)
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sha(INDEX)==LOCK
    index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
    with ThreadPoolExecutor(max_workers=3)as pool:
        vals=[v for v in pool.map(one,index)if v is not None]
    states,scores=map(np.stack,zip(*vals))
    np.savez(D/'TRAIN-ring.npz',states=states,scores=scores)
    print('support',len(states))
    print(np.nanpercentile(states,[10,50,90],axis=0).round(3))
    for j,m in enumerate(scores.mean(0)):
        print(j,[(int(k+15),round(float(m[k]),3))for k in np.argsort(m)[-5:]])

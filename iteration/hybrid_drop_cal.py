"""Offline TRAIN release calibration and public-only development metadata."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from hybrid_sponge_box import read_case,OtherTray
from hybrid_sponge_seat_check import source,frames
from g1_world_codec import observe
from tray_geometry import camera,plane,pixels,locate,rectify,screen,world
from night_chain_angle_policy import rotated,desk

D=Path('out/recheck/hybrid-sponge/drop')
OFF=np.load('out/finish/rim-fit.npz')['offset']

def visual(q,rgb,b):
    c=camera(q);cam=b@c
    top=rectify(rgb,c)
    main=locate(top)
    good=main is not None and main[3] is not None and main[2]>=2.
    anchor=other.locate(top)
    extra=main if good else rotated(top)
    def fix(x):
        if x is None:return np.full(2,np.nan)
        return plane(cam,pixels(c,np.r_[x,.79]),.765)
    orig=main[0] if good else (anchor[0] if anchor and anchor[1]>.37 else None)
    if orig is not None:original=(b@np.r_[orig,.79,1])[:2]
    else:original=np.full(2,np.nan)
    if extra is not None:
        edge,score=desk(top,screen(extra[0]),extra[1])
        a=fix(extra[0]);w=fix(world(edge))
    else:
        score=0.;a=w=fix(None)
    n=fix(anchor[0] if anchor else None)
    return np.r_[*original,*a,*w,*n,score,anchor[1] if anchor else 0.,float(good)]

def train(i):
    fn=Path(f'out/finish/rim/{i:03}.npz')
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
        if len(a)!=1 or a[0]<33 or a[0]+95>=len(d['actions']):return
        j=a[0]
        cmd=d['actions'][j-1:j+1,15]
        if not (cmd[0]<0 and cmd[1]>0):return
        ix=np.array([j-32,j-8,j,j+95])
        p,r=[d[k][ix]for k in ('obs/eef_pos','obs/eef_quat')]
        obj=d['states/rigid_object/Chamber002/root_pose'][ix-1]
        angles=d['obs/joint_pos'][ix,69]
    _,b=observe(q,p[2],r[2])
    rot=R.from_quat(r[:,1]).as_matrix()*[1.,-1.,-1.]
    off=(rot.transpose(0,2,1)@(obj[:,:3]-p[:,1])[...,None])[...,0]
    return dict(ep=i,tick=j,wrist=p[:,1],rot=rot,object=obj,offset=off,
                gripper=angles,cues=visual(q,rgb,b),base=b)

def archived(row):
    p=Path(row['path']);start=row['tick']
    with np.load(p.with_name('robot.npz'))as z:
        ix=np.arange(start//4-8,start//4+1)
        q,pw,r=z['q'][ix],z['p'][ix],z['r'][ix]
        angles=z['g'][ix,1]
    _,b=observe(q,pw,r)
    rot=R.from_quat(r[:,1]).as_matrix()*[1.,-1.,-1.]
    cues=[]
    for j,(k,raw,rgb) in enumerate(frames(p,start,range(-32,1,4))):
        assert k==-32+4*j and np.array_equal(raw,q[j])
        cues.append(visual(raw,rgb,b[j]))
    assert len(cues)==9
    return dict(ep=row['idx'],tick=start,wrist=pw[:,1],rot=rot,gripper=angles,cues=np.stack(cues),base=b)

def save(name,rows):
    vals=[r for r in rows if r is not None]
    np.savez(D/(name+'.npz'),**{k:np.stack([v[k]for v in vals])for k in vals[0]})
    print(name,len(vals),flush=True)

def fresh():
    paths=['lift-a/97310/0','regturn-0/97351/0','registered-1/97350/0','registered-2/97359/0']
    rows=[]
    for i,k in enumerate(paths):
        p=D.parent.parent/'hybrid'/k/'summary.json'
        if not p.exists():continue
        m=json.loads(p.read_text())
        if m['release'] is None:continue
        rows.append(dict(path=str(p),tick=m['release'],idx=59+i,pack=m['events'].get('3_part_in_box_stable'),scene=m['scene']))
    return rows

if __name__=='__main__':
    from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
    cv2.setNumThreads(1)
    D.mkdir(exist_ok=True,parents=True)
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sha(INDEX)==LOCK
    index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
    other=OtherTray()
    with ThreadPoolExecutor(max_workers=3)as pool:
        rows=[dict(path=r['path'],idx=r['idx'],tick=r['tick'],scene=r['scene'],pack=r['pack'])for r in source()]+fresh()
        (D/'archive.json').write_text(json.dumps(rows,indent=2))
        save('archive',pool.map(archived,rows))
        save('TRAIN',pool.map(train,index))

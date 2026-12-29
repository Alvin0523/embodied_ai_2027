"""Fit a box anchor and radial support image from public joint and camera observations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json

import cv2
import numpy as np

from tray_geometry import camera,plane,pixels,locate,rectify,screen,world,border
from night_chain_angle_policy import rotated,desk,OtherTray
from g1_world_codec import observe

D=Path('out/recheck/hybrid-sponge')
N=88
U,V=np.meshgrid(np.arange(-N,N+1,dtype='f')/350,np.arange(-N,N+1,dtype='f')/350)
PLANE=np.stack([U,-V],axis=-1)

def read_case(rgb,q,b,other):
    c=camera(q);cam=b@c
    top=rectify(rgb,c)
    rim=locate(top)
    fallback=rim is None or rim[3] is None or rim[2]<2
    if fallback:rim=rotated(top)
    if rim is None:return
    pos,yaw,conf,hint,line=rim
    ctr=screen(pos)
    anchor=other.locate(top)
    similarity=anchor[1] if anchor else 0.
    gap=np.linalg.norm(ctr-screen(anchor[0])) if anchor else 999.
    if fallback and not (similarity>.37 and gap<15.):return
    edge,strength=desk(top,ctr,yaw)
    edge_dx=(edge-ctr)@np.array([np.cos(yaw),np.sin(yaw)])
    def adjust(local,z):
        ray=pixels(c,np.r_[local,.79])
        return plane(cam,ray,z)
    main=adjust(pos,.765)
    fixed=adjust(world(edge),.765)
    match=adjust(anchor[0],.765) if anchor else np.full(2,np.nan)
    alt=adjust(pos,.805)
    maps=np.dstack((PLANE+main,np.full(PLANE.shape[:2],.765)))
    image=cv2.remap(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),pixels(cam,maps).astype('f'),None,cv2.INTER_LINEAR)
    return np.r_[main,fixed,match,alt,strength,edge_dx,similarity,gap,conf,float(fallback)],image


def train(i):
    f=Path(f'out/finish/seated/{i:03}.npz')
    if not f.exists():return
    path,m,src=ds.source(i,verify=False)
    if src['reduced']:return
    assert src==index[i]['source'] and index[i]['split']=='train'
    with np.load(f)as z:
        assert int(z['ep'])==i and not bool(z['dev'])
        q,rgb=z['raw'],z['im']
    with h5py.File(path,'r')as g:
        d=g['data/demo_0']
        a=np.flatnonzero(np.max(abs(d['obs/joint_pos'][()]-q),axis=1)<1.e-6)
        if len(a)!=1 or a[0]<1:return
        j=a[0]
        p,r=[d[k][j]for k in ('obs/eef_pos','obs/eef_quat')]
        obj=d['states/rigid_object/Chamber002/root_pose'][j-1]
    _,b=observe(q,p,r)
    rec=read_case(rgb,q,b,other)
    if rec is not None:return np.r_[rec[0],i,*obj],rec[1]


def archived(row):
    from night_chain_probe import frames
    p=Path(row['path']);start=row['tick']
    z=dict(np.load(p.with_name('robot.npz')))
    _,b=observe(z['q'],z['p'],z['r'])
    items=[]
    for k,q,rgb in frames(p,start,range(4,245,4)):
        j=(start+k)//4
        rec=read_case(rgb,q,b[j],other)
        if rec is None:continue
        items.append((np.r_[rec[0],k,z['g'][j,1],z['p'][j,1,2]-z['p'][start//4+1,1,2]],rec[1]))
    if items:
        states,images=map(np.stack,zip(*items))
        np.savez(D/'box'/('%03d.npz'%row['idx']),states=states,images=images)


if __name__=='__main__':
    from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
    cv2.setNumThreads(1)
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sha(INDEX)==LOCK
    index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
    other=OtherTray()
    (D/'box').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3)as pool:
        vals=[v for v in pool.map(train,index)if v is not None]
        states,images=map(np.stack,zip(*vals))
        np.savez(D/'TRAIN-box.npz',states=states,images=images)
        print('support',len(states))
        for j in [0,2,4,6]:
            offset=states[:,j:j+2]-states[:,15:17]
            print(j,np.nanpercentile(offset*1000,[10,50,90],axis=0).round(2),np.nanpercentile(np.linalg.norm(offset,axis=1)*1000,[10,50,90]).round(2))
        archive=json.loads((D.parent/'night-chain-angle/release-list.json').read_text())
        add=json.loads((D.parent/'night-chain-shape/independent.json').read_text())
        rows=[dict(path=r['path'],tick=r['tick'],idx=i)for i,r in enumerate(archive+add)]
        for j in range(0,len(rows),5):
            list(pool.map(archived,rows[j:j+5]))
            print('archive',j,flush=True)

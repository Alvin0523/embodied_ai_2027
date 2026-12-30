"""Align TRAIN observations and held part centers for a supervised install pose estimator.
This job stays offline. No simulator source code or development poses are used.
"""
import sys;sys.path.append('ecm2027_sim_track')
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
import json,torch,numpy as np
ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
assert sha(INDEX)==LOCK
index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
rows=torch.load('out/recheck/frontier-late/geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
training=[r for r in rows if not r['dev']]
def read_source(ep):
    path,m,src=ds.source(ep,verify=False)
    assert src==index[ep]['source'] and index[ep]['split']=='train'
    return path,src

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
from scipy.spatial.transform import Rotation as R
D=Path('out/recheck/field')
def sample(r):
    ep=int(r['ep'])
    if ep==159:return 'excluded'
    path,src=read_source(ep)
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        acts=d['actions'][:,15]
        shift=int(src['source_offset'])
        i,j=int(r['i'])+shift,int(r['j'])+shift
        if not(80<i<j-60 and j+40<len(acts)):return 'short'
        if not(acts[i-1]>=0 and np.all(acts[i:j]<0) and acts[j]>=0):return 'alignment'
        ticks=np.array([i,i+16,i+48,(i+j)//2,j-32,j-16,j-8,j,j+40])
        if not np.all(np.diff(ticks)>0):return 'too_short'
        p=d['obs/eef_pos'][ticks,1]
        q=d['obs/eef_quat'][ticks,1]
        angle=d['obs/joint_pos'][ticks,69]
        truth='states/rigid_object/Chamber002_01/root_pose' in d
        mu=np.full((len(ticks),7),np.nan)
        prior=np.full(3,np.nan)
        if truth:
            mu=d['states/rigid_object/Chamber002_01/root_pose'][ticks-1]
            prior=d['states/rigid_object/Chamber002/root_pose'][int(min(48,i-20)),:3]
            if not np.isfinite(np.r_[mu.ravel(),prior]).all():return 'nan'
        if not np.isfinite(np.r_[p.ravel(),q.ravel(),angle]).all():return 'nan'
        rot=R.from_quat(q).as_matrix()*[1.,-1.,-1.]
        offset=(rot.transpose(0,2,1)@(mu[:,:3]-p)[...,None])[...,0]
        if np.linalg.norm(offset[7])>.50:return 'grip_miss'
        return dict(ep=ep,truth=truth,tick=ticks,angle=angle,wrist=p,rot=rot,object=mu,offset=offset,old=prior)
def main():
    dest=D/'replacement-expanded-TRAIN.npz'
    assert not dest.exists()
    data=[];excluded=Counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,v in enumerate(pool.map(sample,training)):
            if isinstance(v,str):excluded[v]+=1
            else:data.append(v)
            if not (i+1)%75:print(i+1,'eligible',len(data),dict(excluded),flush=True)
    print('rows',len(data),dict(excluded))
    assert len(data)>100
    print('labels',sum(int(r['truth'])for r in data))
    np.savez(dest,**{k:np.stack([r[k]for r in data])for k in data[0]})
    print('saved',dest)
if __name__=='__main__':main()

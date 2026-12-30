"""Generate training-only annotations for held-sponge localization.

Stored sponge centers are supervision. Never open the state logs in a policy.
The inputs are reconstructed from the same measured poses used online.
"""
import sys;sys.path.append('ecm2027_sim_track')
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
import json,numpy as np
ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
assert sha(INDEX)==LOCK
index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
def read_source(ep):
    path,m,src=ds.source(ep,verify=False)
    assert src==index[ep]['source'] and index[ep]['split']=='train'
    return path,src

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
from scipy.spatial.transform import Rotation as R
D=Path('out/recheck/field')

examples=np.load(D/'expert.npz')['labels']
grasp={int(item[0]):int(item[5])for item in examples}

labels=np.load(D/'loaded-pad.npz')['episodes']
archive=np.load(D/'loaded-pad.npz')
from scipy.spatial.transform import Rotation
def collect(rec):
    ep,i,u,v,k,l,*center=rec
    i,ep,k,l=map(int,(i,ep,k,l))
    if ep==159:return 'excluded'
    path,src=read_source(ep)
    n=int(u)+int(src['source_offset'])
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        key='states/rigid_object/spongebody/root_pose'
        if key not in d:return 'no_label'
        if n<1 or n+2*l-2>=len(d['actions']):return 'truncated'
        x=samples[k:k+l]
        if not np.allclose(x[0,11:14],d['obs/eef_pos'][n,1],atol=1e-5):return 'misaligned'
        assert np.allclose(x[0,14:17],Rotation.from_quat(d['obs/eef_quat'][n,1]).as_matrix()[:,0],atol=2e-5)
        if d['actions'][n,15]>0:return 'open'
        # Every 4 simulator ticks. Match sensor t to state after action t-1.
        obj=d[key][n-1:n-1+2*l:4,:3]
        a=x[::2]
        assert len(a)==len(obj)
        valid=np.isfinite(obj).all(1)
        if not valid.all():return 'non_finite'
        return np.c_[np.full(len(a),ep),a[:,:24],np.broadcast_to(center,(len(a),3)),obj].astype('f')
def main():
    global samples
    dst=D/'spatial-pad-TRAIN.npz'
    assert not dst.exists()
    samples=archive['x']
    bags=[];counts=Counter()
    with ThreadPoolExecutor(2) as pool:
        for j,a in enumerate(pool.map(collect,labels)):
            if isinstance(a,str):counts[a]+=1
            else:bags.append(a)
            if j%100==0:print('checked',j,'labelled',len(bags),counts,flush=True)
    x=np.concatenate(bags)
    assert len(bags)==len(set(x[:,0])) and len(bags)>160 and x.shape[1]==31
    print('aligned',len(bags),'rows',len(x),'excluded',counts)
    with dst.open('xb') as f:np.savez(f,inputs=x[:,:28],supervision=x[:,28:],index=archive['index'])
if __name__=='__main__':main()

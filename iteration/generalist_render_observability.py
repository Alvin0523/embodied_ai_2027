"""Train-only, leave-one-recorded-state-out check on measured jitter labels.
No actor controls, held-out real episodes or exported predictors.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]/'out/recheck/generalist-render'
def features(a,b,grid):
    x=np.concatenate((a,b),axis=0)
    n,h,w,c=x.shape
    assert h%grid==w%grid==0
    # Channelwise mean measurements only. No pixels are altered or redistributed.
    return x.reshape(n,grid,h//grid,grid,w//grid,c).mean((2,4)).reshape(n,-1)
def kernel(z,tr):
    centered=z-z[tr].mean(0)
    scaled=centered/np.sqrt(np.square(centered[tr]).sum(1).mean())
    return scaled@scaled[tr].T
def errors(e):
    return dict(xy_mm=np.round(np.linalg.norm(e[:,:2],axis=1).mean()*1000,2),
                yaw_deg=np.round(np.rad2deg(abs(e[:,2])).mean(),3))
def evaluate(z,labels,origins,kind):
    prediction=np.zeros_like(labels)
    for k in range(4):
        te=origins==k
        tr=(~te)&(kind!='repeat')&(kind!='original')
        train=labels[tr];mu=train.mean(0)
        if z is None:continue
        K=np.stack([kernel(v,tr) for v in z]).mean(0)
        alpha=np.linalg.solve(K[tr]+.1*np.eye(len(train)),train-mu)
        prediction[te]=mu+K[te]@alpha
    err=labels-prediction
    return {k:errors(err[kind==k]) for k in ('perturbed','nominal','original')}

def run():
    report=json.loads((ROOT/'95177/0/summary.json').read_text())
    assert report['pose_pass'] and report['rgb_pass']
    with np.load(ROOT/'95177/0/observations.npz') as a,np.load(ROOT/'input/reference.npz') as b,np.load(ROOT/'95177/0/labels.npz') as z:
        obs={k:a[k] for k in a.files if k.endswith('_rgb')};ref={k:b[k] for k in obs}
        ori=np.r_[z['nominal_index']//10,np.arange(4)]
        kind=np.r_[z['kind'],np.array(['original']*4)]
        pose=z['root_xyzw']
    roots=np.concatenate((pose,pose[::10]),axis=0)
    target=np.c_[roots[:,:2]-[.4,-.85],Rotation.from_quat(roots[:,3:]).as_euler('xyz')[:,2]-np.pi/2]
    out={'constant':evaluate(None,target,ori,kind)}
    print('constant',out['constant'])
    for g in (8,16,32):
        vecs={k:features(v,ref[k],g) for k,v in obs.items()}
        head=[v for k,v in vecs.items() if k.startswith('first')]
        hands=[v for k,v in vecs.items() if not k.startswith('first')]
        for key,featureset in [('head',head),('wrists',hands),('all',head+hands)]:
            name=key+'_'+str(g)
            out[name]=evaluate(featureset,target,ori,kind)
            print(name,out[name])
    (ROOT/'95177/0/readout.json').write_text(json.dumps(dict(results=out,note='Offline proof-of-signal only. Leave one recorded start state out per fold. All four states belong to the same training demonstration. Absolute pose labels are measured scene readback, never predictor inputs. Only 32 perturbed views. No policy or success inference.'),default=float,indent=2)+'\n')
if __name__=='__main__':run()

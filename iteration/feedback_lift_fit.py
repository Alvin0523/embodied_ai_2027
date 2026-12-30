"""Cross-validate relative rotations during the initial sponge lift using TRAIN only."""
import numpy as np,json,torch
from scipy.spatial.transform import Rotation as R
from pathlib import Path
D=Path('out/recheck/field')
d=torch.load('out/finish/data.pt',weights_only=True,mmap=True,map_location='cpu')
i=torch.where((d['until']==0)&~d['dev'])[0].numpy()
i=i[(i+14<len(d['x']))]
i=i[(d['episode'][i]==d['episode'][i+14]).numpy()&(d['until'][i+14]==-56).numpy()]
ii=i[:,None]+np.arange(15)
assert not d['dev'][ii].any()
x=d['x'][ii].float().numpy();ep=d['episode'][i].numpy().astype(int)
print('cases',len(x),len(np.unique(ep)))
def rot(x):
 u=x[...,:3];v=x[...,3:];return np.stack((u,v,np.cross(u,v)),axis=-2)
q=rot(x[...,30:36])
r=rot(x[...,12:18])
w=x[...,21:24];meas=x[...,3:6]
tip=meas-.21*r[...,0]
Y=R.from_matrix((q@np.swapaxes(q[:,:1],-2,-1)).reshape(-1,3,3)).as_rotvec().reshape(len(x),-1,3)
err=R.from_matrix((q@np.swapaxes(r,-2,-1)).reshape(-1,3,3)).magnitude().reshape(len(x),-1)
def feat(p,q,dz,mode):
    # Relative elevation drives the regression, no replay clock at inference.
    s=np.asarray(dz).reshape(-1,1)/.4
    a=np.concatenate([s,s*s],1)
    if mode=='height':return a
    pose=np.concatenate([q.reshape(-1,9),5*(p-[.35,-.30,1.])],1)
    return np.concatenate([a,s*pose,.5*s*s*pose],1)

def fit():
    dz=(w-w[:,:1])[...,2]
    angle=np.linalg.norm(Y,axis=-1)
    ok=(dz>.012)&(dz<.50)&(angle<1.5)&(x[...,37]>1.)&(x[...,37]<1.665)
    ok&=(np.linalg.norm(meas-w,axis=-1)<.11)
    a,b=np.where(ok)
    # Weight each episode once. Some grips reach the top of this window faster.
    ids=ep[a]
    reg=Y[a,b]
    mass=1./np.bincount(a)[a]
    def metrics(d):
        return np.round(np.percentile(np.linalg.norm(d,axis=-1)*180/np.pi,[50,90]),3).tolist()
    art=dict(split='train',folds=5,episodes=len(np.unique(ids)),source=len(ep),rows=len(reg),
             frozen_error=metrics(reg),models={})
    speed=np.diff(w[...,2],axis=1)
    speed=speed[ok[:,1:]]*.6
    art['speed']=np.percentile(speed[speed>0],[50,75,90]).tolist()
    print({k:v for k,v in art.items() if k!='models'})
    for mode in ('height','pose'):
        inputs=feat(w[a,0],q[a,0],dz[a,b],mode)
        def ridge(tr):
            h=inputs[tr]; ht=h.T*mass[tr]
            return np.linalg.solve(ht@h+np.eye(h.shape[1])*.12,ht@reg[tr])
        predicted=np.zeros_like(reg)
        for i in range(5):
            test=ids%5==i
            predicted[test]=inputs[test]@ridge(~test)
        W=ridge(np.ones(len(reg),bool))
        err=metrics(reg-predicted)
        assert err[0]<.8*art['frozen_error'][0] and err[1]<art['frozen_error'][1]
        print(mode,err)
        art['models'][mode]=dict(weights=W.tolist(),degrees=err)
    with (D/'lift-orientation-v1.json').open('x') as f:json.dump(art,f,indent=2)
if __name__=='__main__':fit()

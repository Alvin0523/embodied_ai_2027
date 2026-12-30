import numpy as np,json
from pathlib import Path
D=Path('out/recheck/field')
data=np.load(D/'loaded-pad.npz')
X=data['x'];L=data['episodes']
C=np.median(L[:,6:8],axis=0)
rows=[]
for ep in L:
  k,l=ep[4:6].astype(int)
  x=X[k:k+l]
  p=x[:,11:14]-.21*x[:,14:17]
  xy=p[:,:2]-C
  ok=(x[:,1]>.9)&(x[:,1]<1.65)&(xy[:,0]>.125)&(xy[:,0]<.34)&(np.abs(xy[:,1])<.195)&(x[:,16]>.75)
  inside=np.flatnonzero(ok&(p[:,2]<1.015))
  if len(inside)<3:continue
  w=np.flatnonzero(ok&(p[:,2]>1.055)&(p[:,2]<1.20)&(np.arange(len(p))<=inside[0]))
  if len(w)<3:continue
  j=w[np.argmin(np.linalg.norm(p[w]-np.r_[C+[.23,-.10],1.12],axis=1))]
  a=x[j]; b=a[20:22]
  vec=b-p[j,:2]
  theta=np.arctan2(a[23],a[22])
  rows.append(np.r_[ep[0],vec,theta,a[14:20],xy[j],p[j,2],b-C])
A=np.array(rows)
mask=(abs(A[:,3]-np.pi/2)<.46)&(A[:,2]<-.35)&(A[:,2]>-.85)
B=A[mask]
yaw=B[:,3]
forward=-np.cos(yaw)*B[:,1]-np.sin(yaw)*B[:,2]
z=np.load('out/recheck/hybrid-sponge/drop/TRAIN.npz')
assert len(L)==800 and len(B)==323 and len(z['ep'])==365
model=dict(split='train',qualifying=len(B),forward_m=np.quantile(forward,[.15,.5,.85]).tolist(),
    target_plane_m=float(np.median(z['object'][:,3,2])),drop_episodes=len(z['ep']))
print(model)
with (D/'entry-pose-v1.json').open('x')as f:json.dump(model,f,indent=2)

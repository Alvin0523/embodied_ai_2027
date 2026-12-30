"""Minimum inner clearance on loaded translations past the pedestal. Training demonstrations only."""
import numpy as np,json
from pathlib import Path
D=Path('out/recheck/field')
z=np.load(D/'loaded-pad.npz')
X=z['x'];m=z['episodes']
C=np.median(m[:,6:8],axis=0)
def fit():
 evidence={}
 for side in (0,1):
    rows=[]
    for r in m:
        k,l=map(int,r[4:6])
        x=X[k:k+l];p=x[:,11:14]-.21*x[:,14:17]
        q=p[:,:2]-C
        # Cross a central stripe while the sponge stays below the rim.
        good=(x[:,1]>.9)&(x[:,1]<1.63)&(p[:,2]>.91)&(p[:,2]<1.14)&(q[:,side]>-.1)&(q[:,side]<.10)&(q[:,1-side]<0)&(q[:,1-side]>-.34)
        spans=np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2)
        segments=[]
        for a,b in spans:
            if b-a<5 or np.ptp(q[a:b,side])<.115:continue
            w=q[a:b,side]
            if np.min(w)>-.04 or np.max(w)<.04:continue
            xy=q[a:b]
            dist=np.linalg.norm(xy,axis=1)
            segments.append([np.min(dist),np.median(dist),np.median(p[a:b,2])])
        if segments:rows.append(np.median(segments,axis=0))
    assert len(rows)>10
    name=('x_neg','y_pos')[side]
    evidence[name]=dict(demos=len(rows),q=np.percentile(rows,[15,35,50,70,85],axis=0).tolist())
    print(name,len(rows),np.array(evidence[name]['q']).round(3))
 return dict(split='train',episodes=len(m),quantiles=[15,35,50,70,85],faces=evidence)
if __name__=='__main__':
 v=fit()
 with (D/'transfer-clearance-v1.json').open('x') as f:json.dump(v,f,indent=2)

"""Estimate working envelope from demonstration wrist poses, relative to the original inside grasp."""
from transfer_wipe_fit import *
from scipy.spatial.transform import Rotation as Rot
def tips(a):
    return a[:,7:10]-.21*Rot.from_quat(a[:,10:14]).as_matrix()[:,:,0]
def items(p):
    with np.load(p) as z:g,u,v,ep,dev=[int(z[k]) for k in ('g','u','v','episode','dev')]
    if v-u<300:return
    _,a,_=load(ep)
    t=travel(a[g:v])[:-1]
    w=tips(a[g:v]);turn=Rot.from_euler('z',t[:,2:3].copy()).as_matrix()
    d=(turn@w[:,:,None])[:,:,0]+np.c_[t[:,:2],np.zeros(len(t))]-w[0]
    j=u-g
    keep=np.where((np.arange(len(t))>j+130)&(w[:,2]<1.06)&(np.linalg.norm(velocity(a[g:v]),axis=1)<.12))[0]
    if len(keep)<15:return
    low=keep[w[keep,2]<=np.percentile(w[keep,2],12)]
    k=keep[:40]
    p=Rot.from_quat(a[g+low,10:14]).as_matrix()
    return ep,dev,d[j],np.median(d[k],0),np.median(d[low],0),np.median(w[low],0),np.median(a[g+low,7:10],0),np.median(p[:,:,0],0),np.median(w[low,2])-w[j,2],w[j,2]
if __name__=='__main__':
    with ThreadPoolExecutor(6) as ex:rows=[r for r in ex.map(items,sorted(Path('out/finish/cache').glob('???.npz'))) if r]
    x=[np.stack(q) for q in zip(*rows)]
    tr=x[1]==0;print('train/dev',sum(tr),sum(~tr))
    for k,j in enumerate(x[2:]):print(k+2,np.percentile(j[tr],[10,50,90],0).round(3))
    np.savez('out/recheck/envelope.npz',*x)

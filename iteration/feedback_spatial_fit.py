"""Group-held-out pose estimation. Rollouts are excluded from training and selection."""
from feedback_spatial import pack,points,features,project,FIT
import numpy as np,json
from pathlib import Path
D=Path('out/recheck/field')
z=np.load(D/'spatial-pad-TRAIN.npz');x=z['inputs'].astype(float);obj=z['supervision'].astype(float)
ep=x[:,0].astype(int);age=x[:,1].astype(int);g=x[:,2];p=x[:,12:15];r=np.stack([x[:,15:18],x[:,18:21],np.cross(x[:,15:18],x[:,18:21])],2)
tip=p-.21*r[:,:,0];anchor=x[:,25:28]
def stats(v):return np.round(np.percentile(v,[5,50,95],axis=0),4)
inside=(np.max(np.abs(tip[:,:2]-anchor[:,:2]),axis=1)<.38)&(tip[:,2]<1.1)&(tip[:,2]>.78)&(g>.9)&(g<1.66)&(age>=124)
dlocal=np.einsum('nji,nj->ni',r,obj-tip)
def test():
    held=inside&(np.linalg.norm(dlocal,axis=1)<.135)
    rows=np.flatnonzero(held)
    h=pack(p,r,g)
    first=rows-age[rows]//4
    q=[rows,first,first+7,first+20,rows-4,rows-10]
    for j in q:assert (ep[j]==ep[rows]).all() and (j<=rows).all()
    bag=[h[j]for j in q]
    ids=ep[rows]
    yy=dlocal[rows]
    mass=1./np.bincount(ids)[ids]
    wk=5
    def error(pred):
        d=np.linalg.norm(yy-pred,axis=1)*1000
        return [float(np.round(v,2)) for v in [np.median(d),np.percentile(d,90),np.mean([d[ids==i].mean()for i in np.unique(ids)])]]
    out=dict(kind='train',folds=wk,episodes=len(np.unique(ids)),records=len(yy),all_interior=int(inside.sum()),
             metrics=['median_mm','p90_mm','mean_by_episode_mm'],models={},table={})
    table=out['table']
    table['tip']=error(np.zeros_like(yy))
    y0=np.zeros_like(yy)
    for i in range(wk):y0[ids%wk==i]=np.median(yy[ids%wk!=i],axis=0)
    table['fixed_in_hand']=error(y0)
    for mode in ('current','scene','grasp','spatial'):
        a=features(bag,anchor[rows],mode)
        def fit(mask):
            values=a[mask]
            m=mass[mask]
            mu=values.mean(0);std=np.maximum(.06,values.std(0))
            b=np.average(yy[mask],axis=0,weights=m)
            x0=np.clip((values-mu)/std,-4.,4.)
            w=np.linalg.solve(x0.T@(m[:,None]*x0)+6.*np.eye(a.shape[1]),x0.T@(m[:,None]*(yy[mask]-b)))
            return dict(w=w.tolist(),mean=mu.tolist(),std=std.tolist(),bias=b.tolist())
        pred=np.zeros_like(yy)
        for i in range(wk):
            use=ids%wk==i
            pred[use]=project(a[use],fit(~use))
        table[mode]=error(pred)
        out['models'][mode]=fit(np.ones(len(rows),bool))
        print(mode,len(yy),len(np.unique(ids)),table[mode])
    print(table,'excluded unheld or extreme',int(inside.sum()-len(rows)))
    with FIT.open('x')as f:json.dump(out,f)
if __name__=='__main__':test()

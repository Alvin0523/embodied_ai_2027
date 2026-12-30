"""Leave-one-start-out comparison on completed +X approaches, for development only."""
from pathlib import Path
import json,numpy as np
D=Path('out/recheck/field')
def run():
    paths=sorted((D/'depth-wall-v1').glob('*.json'))
    samples=[json.loads(p.read_text())for p in paths]
    if len(samples)<8:raise ValueError('insufficient observations')
    ids=np.array([s['start']for s in samples])
    y=np.array([s['label']for s in samples])
    unique=np.unique(ids)
    print('rows',len(ids),'successes',int(y.sum()),'starts',len(unique),'starts with hits',len(np.unique(ids[y==1])),flush=True)
    def data(k):return np.array([[a[k]for a in s['samples']]for s in samples])
    motion=data('pose')
    rgb=data('rgb')
    depth=data('depth')
    assert np.isfinite(motion).all() and np.isfinite(depth).all()
    def history(x):
        return np.hstack([x.mean(1),x[:,-1]-x[:,0]])
    def predict(x,target,split,penalty=1.,balance=True):
        pred=np.zeros(len(split))
        for k in np.unique(split):
            use=split!=k
            values=x[use];truth=target[use]
            if balance:
                weights=np.array([1./(np.sum(truth==v)*2) for v in truth])
            else:weights=np.ones(len(truth))/len(truth)
            f=np.clip((x-values.mean(0))/np.maximum(values.std(0),1.e-5),-3.,3.)
            b=np.average(truth,weights=weights)
            z=f[use]
            w=np.linalg.solve(z.T@(z*weights[:,None])+np.eye(z.shape[1])*penalty,z.T@(weights*(truth-b)))
            pred[~use]=b+f[~use]@w
        return pred
    def info(p):
        pos,neg=p[y==1],p[y==0]
        auc=np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg))
        pred=p>.5
        return dict(auc=round(float(auc),3),hits=int(np.sum(pred & (y==1))),
                    false_go=int(np.sum(pred & (y==0))),missed_hit=int(np.sum(~pred & (y==1))),
                    correct_hold=int(np.sum(~pred & (y==0))))
    features={'now':motion[:,-1],'geometry':history(motion),
              'depth_only':history(depth),'geometry_rgb':history(np.concatenate((motion,rgb),2)),
              'geometry_rgb_depth':history(np.concatenate((motion,rgb,depth),2))}
    results={}
    for k,v in features.items():
        pred=predict(v,y,ids)
        results[k]=info(pred)
        print(k,results[k],flush=True)
    # Depth calibration against an observable *kinematic proxy*, not
    # ground-truth sponge depth, using only training-fold alignment.
    x=depth.reshape(-1,depth.shape[-1]);ref=motion[:,:,-1].reshape(-1)
    p=predict(x,ref,np.repeat(ids,motion.shape[1]),.25,False)
    abs_err=np.abs(ref-p)*1000
    print('calibration proxy error mm',np.percentile(abs_err,[50,90]).round(1),'valid color frames',int(rgb[:,:,0].sum()))
    report=dict(scope='development only',trials=len(samples),starts=len(unique),hit_starts=len(np.unique(ids[y==1])),
                hits=int(y.sum()),per_start={str(i):[int(y[ids==i].sum()),int((ids==i).sum())]for i in unique},
                rows=[r['job']for r in samples],model=samples[0]['model'],methods=results,
                proxy_depth_mm=np.percentile(abs_err,[50,90]).tolist(),visible=int(rgb[:,:,0].sum()))
    tag=str(len(samples))
    path=D/f'depth-review-{tag}.json'
    path.write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()

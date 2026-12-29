"""Cross-validated pose-in-hand and tray calibration on TRAIN only."""
import json
import numpy as np
from feedback_field_fit import D
from hybrid_drop_fit import fit,build,D as GRIP

def xfeatures(p0,r0,r,g,center):
    # Current orientation and aperture plus the fully observable pickup pose.
    offset=(center-(p0-.26*r0[...,0]))*15.
    rel=np.einsum('...ji,...j->...i',r0,offset)
    shape=p0.shape[:-1]
    def flat(x):return x.reshape(shape+(9,))
    col=lambda v:np.asarray(v).reshape(shape+(1,))
    return np.concatenate([np.ones(shape+(1,)),flat(r.swapaxes(-2,-1)),col((g-1.59)*20.),
                           offset,rel,flat(r0),flat(r@r0.swapaxes(-2,-1))],axis=-1)

def train():
    db=np.load(D/'expert.npz')
    grip=np.load(GRIP/'TRAIN.npz')
    rows,labels=db['x'],db['labels']
    ids=np.repeat(grip['ep'],3)
    assert len(set(ids))==365 and len(labels)==802
    queried=[]
    for ep in grip['ep']:
        i,=np.flatnonzero(labels[:,0]==ep)
        k,l=labels[i,-2:]
        obs=rows[k:k+l]
        j=np.abs(obs[:,0]-labels[i,5]-16).argmin()
        assert abs(obs[j,0]-labels[i,5]-16)<2
        queried.append(obs[j,12:21])
    init=np.repeat(queried,3,axis=0)
    p0=init[:,:3]
    r0=np.stack((init[:,3:6],init[:,6:9],np.cross(init[:,3:6],init[:,6:9])),axis=2)
    pos=grip['wrist'][:,:3].reshape(-1,3)
    R=grip['rot'][:,:3].reshape(-1,3,3)
    g=grip['gripper'][:,:3].reshape(-1)
    obj=grip['object'][:,:3,:3].reshape(-1,3)
    tip,original=build(R,g,3)
    y=obj-pos-tip
    residual=np.einsum('nji,nj->ni',R,y)
    def model(mask):
        mu=np.median((p0-.26*r0[:,:,0])[mask],axis=0)
        x=xfeatures(p0,r0,R,g,mu)
        weights=fit(x[mask],residual[mask])
        return mu,weights,x
    legacy=np.zeros_like(y)
    pred=np.zeros_like(y)
    for k in range(5):
        test=ids%5==k
        mu,weights,x=model(~test)
        pred[test]=np.einsum('nij,nj->ni',R[test],x[test]@weights)
        legacy[test]=original[test]@fit(original[~test],y[~test])
    def error(v):
        mm=np.linalg.norm((v-y)[:,:2],axis=1)*1000.
        return np.percentile(mm,[50,90]).round(2).tolist()
    mu,w,x=model(np.ones(len(ids),dtype=bool))
    for j in (0,23,304):
        np.testing.assert_allclose(xfeatures(p0[j],r0[j],R[j],g[j],mu),x[j],atol=1.e-5)
    truth=grip['object'][:,3,:2]
    visual=grip['cues'][:,:2]
    ok=np.isfinite(visual).all(1)
    bias=np.median((truth-visual)[ok],axis=0)
    report=dict(split='train',poses=len(ids),episodes=365,grasp_sample=16,folds=5,xy_median_p90_mm=error(pred),
                original=error(legacy),visual_matches=int(ok.sum()),camera_bias=bias.tolist(),mu=mu.tolist(),W=w.tolist())
    print({k:v for k,v in report.items() if k!='W'})
    dst=D/'memory-v1.json'
    with dst.open('x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':train()

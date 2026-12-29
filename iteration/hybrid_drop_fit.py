"""Fit old-part centroid from wrist orientation, measured position and jaw opening.

TRAIN measured positions only for supervised targets. Estimates at eight ticks
before expert release are included, allowing a short correcting move. Robust
leave-episode-out errors estimate whether a correction would be justified.
"""
import numpy as np
import json
from pathlib import Path
D=Path('out/recheck/hybrid-sponge/drop')


def build(r,g,mode):
    tip=r@np.array([-.26,0.,0.])
    n=len(r);X=np.ones((n,1))
    if mode>=1:X=np.column_stack([X,r[:,:,0]])
    if mode>=2:X=np.column_stack([X,r[:,:,1],r[:,:,2]])
    if mode>=3:X=np.column_stack([X,(g-1.59)*20.])
    if mode>=4:X=np.column_stack([X,r[:,:,0]*((g-1.59)*20.)[:,None]])
    if mode>=5:X=np.column_stack([X,(r[:,:,0,None]*r[:,None,:,0]).reshape(n,-1)])
    return tip,X


def fit(X,y):
    w=np.ones(len(y))
    for _ in range(6):
        gram=(X.T*w)@X
        ridge=np.diag(np.r_[1.e-5,np.full(X.shape[1]-1,.65)])
        W=np.linalg.solve(gram+ridge,(X.T*w)@y)
        residual=np.linalg.norm(X@W-y,axis=1)
        w=np.minimum(1.,.015/np.maximum(residual,1.e-9))
    return W


def train():
    z=np.load(D/'TRAIN.npz')
    ids=np.repeat(z['ep'],3)
    pos=z['wrist'][:,:3].reshape(-1,3)
    rot=z['rot'][:,:3].reshape(-1,3,3)
    angles=z['gripper'][:,:3].reshape(-1)
    obj=z['object'][:,:3,:3].reshape(-1,3)
    assert np.isfinite(obj).all() and len(set(ids))==365
    for mode in range(6):
        tip,x=build(rot,angles,mode)
        y=obj-pos-tip
        pred=np.zeros_like(y)
        for k in range(5):
            dev=ids%5==k;tr=~dev
            W=fit(x[tr],y[tr])
            pred[dev]=x[dev]@W
        d=pred-y
        u=np.linalg.norm(d[:,:2],axis=1)*1000
        v=np.abs(d[:,2])*1000
        live=(rot[:,1,1]<-.78)&(rot[:,0,0]>.28)
        print('TRAIN',mode,'median,p90',np.percentile(np.c_[u,v],[50,90],axis=0).round(1).ravel(), 'similar',sum(live),np.percentile(u[live],[50,90]).round(1))
        W=fit(x,y)
        print('sparsity',np.max(abs(W)),end=' ')
        report(W,mode)
        if mode==3:
            ref=z['object'][:,3,:2]
            cue=z['cues'][:,6:8]
            keep=z['cues'][:,9]>.54
            correction=np.median((ref-cue)[keep],axis=0)
            print('alignment',len(ref[keep]),correction,np.percentile(np.linalg.norm(ref[keep]-cue[keep]-correction,axis=1)*1000,[50,80,90]))
            (D/'proposal.json').write_text(json.dumps(dict(episodes=len(set(ids)),split='train',mode=mode,W=W.tolist(),support=int(keep.sum()),bias=correction.tolist(),p90=float(np.percentile(u[live],90)*.001)),indent=2))


def report(W,mode):
    z=np.load(D/'archive.npz')
    rows=json.loads((D/'archive.json').read_text())
    rot=z['rot'][:,-1]
    angles=z['gripper'][:,-1]
    tip,x=build(rot,angles,mode)
    pred=z['wrist'][:,-1]+tip+x@W
    target=np.nanmedian(z['cues'][:,-5:,6:8],axis=1)
    err=(pred[:,:2]-target)*1000
    dist=np.linalg.norm(err,axis=1)
    outcome=np.array([bool(r['pack']) for r in rows])
    auc=np.mean(dist[~outcome,None]>dist[outcome])
    print('archive',round(auc,3), [(int(y),np.median(err[outcome==y],axis=0).round(),round(np.median(dist[outcome==y]),1))for y in [True,False]],'last6', np.round(dist[-6:]))
    if mode==3:
        for m in [True,False]:
            q=outcome==m
            print('xyz',m,np.percentile(np.c_[err,(pred[:,2]-.80)*1000][q],[10,50,90],axis=0).round())
        for j in range(len(rows)):
            if rows[j]['scene'] not in [1217,3541,6361] and j<55:continue
            print('dev',j,rows[j]['scene'],outcome[j],np.r_[err[j],dist[j],(pred[j,2]-.80)*1.e3].round())


if __name__=='__main__':train()

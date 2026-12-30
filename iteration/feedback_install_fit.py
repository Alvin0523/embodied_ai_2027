"""Episode grouped held-part localization. Public inputs only, with offline demonstration labels."""
from pathlib import Path
import json,numpy as np
from feedback_memory_fit import xfeatures
from hybrid_drop_fit import fit
D=Path('out/recheck/field')
def features(p0,a0,R,g,mu,mode):
    feat=xfeatures(p0,a0,R,g,mu)
    body=feat[...,:11]
    if mode==0:return body
    if mode==1:return feat
    # Curvature and articulation terms in the measured hand frame.
    offset=feat[...,11:14]
    return np.concatenate([feat,offset[...,None,:].repeat(3,axis=-2).reshape(feat.shape[:-1]+(9,))*feat[...,1:10],
                 feat[...,1:10]*feat[...,10:11],feat[...,14:17]*feat[...,10:11]],axis=-1)
def train():
    z=np.load(D/'replacement-expanded-TRAIN.npz')
    truth=z['truth']
    n=int(truth.sum())
    assert n==306 and len(z['ep'])==685
    ids=np.repeat(z['ep'][truth],3)
    rot=z['rot'][truth]
    pos=z['wrist'][truth]
    x=pos[:,5:8].reshape(-1,3)
    R=rot[:,5:8].reshape(-1,3,3)
    g=z['angle'][truth,5:8].reshape(-1)
    obj=z['object'][truth,5:8,:3].reshape(-1,3)
    base=x-.21*R[:,:,0]
    y=np.einsum('nji,nj->ni',R,obj-base)
    assert np.isfinite(np.c_[g,y]).all()
    def stats(p):
        e=(p-obj)*1000
        return np.percentile(np.linalg.norm(e[:,:2],axis=1),[50,90]).round(2).tolist()+np.percentile(abs(e[:,2]),[50,90]).round(2).tolist()
    table={'tip':stats(base)}
    models={}
    for q in range(3):
        p=np.repeat(pos[:,q],3,axis=0);a=np.repeat(rot[:,q],3,axis=0)
        for mode in range(3):
            def model(mask):
                mu=np.median((p-.26*a[:,:,0])[mask],axis=0)
                X=features(p,a,R,g,mu,mode)
                W=fit(X[mask],y[mask])
                return mu,W,X
            pred=np.zeros_like(base)
            for k in range(5):
                test=ids%5==k
                mu,W,X=model(~test)
                pred[test]=base[test]+np.einsum('nij,nj->ni',R[test],X[test]@W)
            mu,W,X=model(np.ones(len(ids),dtype=bool))
            np.testing.assert_allclose(X[0],features(p[0],a[0],R[0],g[0],mu,mode),atol=1e-6)
            key=f'view{q}-m{mode}'
            table[key]=stats(pred)
            models[key]=dict(grip_tick=[0,28,80][q],mode=mode,mu=mu.tolist(),w=W.tolist())
            print(key,table[key],flush=True)
    t=z['wrist']-.21*z['rot'][...,0]
    # Use the height difference to the former object's visible grip for
    # control instead of the absolute world frame or an unobserved target.
    # Keep only the empirical held offset for comparison, no scene metadata.
    selected=min(table,key=lambda v:sum(np.array(table[v])*[1.,.45,.25,.15]))
    output=dict(split='train',episodes=n,poses=len(x),folds=5,selected=selected,table=table,models=models)
    print('fingertip',table['tip'],'chosen',selected,'release heights',np.percentile(t[:,7,2],[15,50,85]).round(3))
    with (D/'install-offset-v1.json').open('x')as f:json.dump(output,f,indent=2)
if __name__=='__main__':train()

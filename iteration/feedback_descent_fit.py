"""Fit the application-time load screen on archived development telemetry.
Derive the speed envelope from TRAIN demonstrations only.
"""
import json,sys
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

def demo_profile():
    import torch
    torch.set_num_threads(1)
    db=torch.load('out/recheck/frontier-late/geometry-windows.pt',
                  map_location='cpu',mmap=True,weights_only=True)
    train=[]
    for r in db:
        if r['dev'] or r['ep']==159:continue
        i,j,v=r['i'],r['j'],r['v']
        x=r['x'][i-v-1:j-v].numpy()
        p=int(np.argmax(x[:,3]))
        assert 0<p<len(x)-1 and np.isfinite(x).all()
        train.append(x[p:])
    assert len(train)==685
    # Original grasp height and the same 0.21 m wrist-to-tip transform
    # used by the participant. Column 7 is measured minus requested height.
    heights=np.array([.050,.060,.070,.080,.090,.098,.110,.123])
    med,pos=[],[]
    for h in heights:
        steps=[]
        for x in train:
            cross=np.flatnonzero(x[:,2]<h)
            if not len(cross):continue
            i=int(cross[0])
            if i<4 or i+4>=len(x):continue
            current=x[i,3]-x[i,7]
            following=x[i+4,3]-x[i+4,7]
            steps.append(current-following)
        assert len(steps)>=630
        med.append(np.median(steps))
        pos.append(len(steps))
    print('Training demonstrations',len(train),'valid crossing counts',pos)
    print('Median next four-tick requested shift in mm',np.round(1000*np.array(med),3))
    return heights,np.array(med)


def windows(db,features):
    for key,v in db.items():
        if not v['eligible']:continue
        history=v['rows']
        for i,r in enumerate(history):
            h=-r['goal'][2]
            if h>=.123:continue
            a=[dict(q,wrist_lead_xy=q['wrist'][:2])for q in history[max(i-3,0):i+1]]
            x=features(a,h,r['actual_goal'][:2])
            if x is not None:yield key,x,v,i
            break


def logistic(x,y):
    mu=x.mean(0)
    scale=x.std(0)+1.e-6
    X=np.c_[np.clip((x-mu)/scale,-4.,4.),np.ones(len(x))]
    def objective(w):
        p=X@w
        return np.sum(np.logaddexp(0.,p)-y*p)+3.*(w[:-1]@w[:-1]),X.T@(expit(p)-y)+np.r_[6.*w[:-1],0.]
    res=minimize(objective,np.zeros(X.shape[1]),jac=True,method='BFGS')
    assert res.success
    return mu,scale,res.x


def predict(model,x):
    mu,scale,w=model
    return expit(np.c_[np.clip((x-mu)/scale,-4.,4.),np.ones(len(x))]@w)


def fit(path,features):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a2c0ab5d6158044673b5e0f6a89f234947fdad61af07110c359fd3d9a1e2b5f6'
    rows=list(windows(json.loads(path.read_text()),features))
    x=np.stack([r[1]for r in rows])
    # Supervision is the original policy's post-release visual confirmation.
    miss=np.array([not r[2]['seated']for r in rows],bool)
    scene=np.array([r[2]['scene']for r in rows])
    early=np.array([int(r[0].split('/')[-2])<=102778 for r in rows])
    model=logistic(x[early],miss[early])
    p=predict(model,x)
    for s in np.unique(scene[early]):
        train=early & (scene!=s)
        mask=early & (scene==s)
        p[mask]=predict(logistic(x[train],miss[train]),x[mask])
    for label,subset in (('Earlier, hold each start out',early),('Later development starts',~early)):
        risk=subset&(p>=.50)
        print(label,subset.sum(),'visual failures',sum(subset&miss),
              'screened',risk.sum(),'failures screened',sum(risk&miss),
              'confirmed screened',sum(risk&~miss))
    return model

if __name__=='__main__':
    from hybrid_install import (descent_features,DESCENT_HEIGHT,DESCENT_STEP,
                                 DESCENT_MEAN,DESCENT_SCALE,DESCENT_COEF)
    measured=(*demo_profile(),*fit(Path(sys.argv[1]),descent_features))
    for a,b in zip(measured,(DESCENT_HEIGHT,DESCENT_STEP,DESCENT_MEAN,DESCENT_SCALE,DESCENT_COEF)):
        np.testing.assert_allclose(a,b,atol=1.e-7,rtol=0)
    print('Demonstration speed and archived risk fit match the policy')

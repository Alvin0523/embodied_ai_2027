"""Reproduce the fitted settling model from wrist and grip histories."""
import sys,json
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np
from hybrid_install import early_cross,APPROACH_MEAN,APPROACH_SCALE,APPROACH_FIT


def rows(db):
    # This is only fit and evaluation code. Selection uses earlier offline
    # outcomes. The participant sees the last four measurements at runtime.
    for k,v in db.items():
        hist=v['rows']
        if not v['eligible']:continue
        for i,a in enumerate(hist):
            if -a['goal'][2]>=.098:continue
            x=early_cross(hist[:i+1],-a['goal'][2],a['actual_goal'][:2])
            if x is not None:yield k,x,v,i
            break

def model(x,y):
    mu=x.mean(axis=0)
    sd=x.std(axis=0)+1e-6
    a=np.c_[np.clip((x-mu)/sd,-4.,4.),np.ones(len(x))]
    def loss(w):
        p=a@w
        return np.sum(np.logaddexp(0.,p)-y*p)+2.5*(w[:-1]@w[:-1]),a.T@(expit(p)-y)+np.r_[5.*w[:-1],0.]
    result=minimize(loss,np.zeros(a.shape[1]),jac=True,method='BFGS')
    assert result.success
    return mu,sd,result.x

def fit(db):
    a=list(rows(db))
    x=np.stack([row[1] for row in a])
    ok=np.array([row[2]['seated']for row in a])
    cred=np.array([row[2]['credited']for row in a])
    old=np.array([int(row[0].split('/')[-2])<=102778 for row in a])
    y=np.where(cred,.6*ok+.4,0.)
    mu,sd,w=model(x[old],y[old])
    pred=1-expit(np.c_[np.clip((x-mu)/sd,-4.,4.),np.ones(len(x))]@w)
    for mask in (old,~old):
        flag=mask&(pred>=.44)
        print('Placements',sum(mask),'flagged',sum(flag),'missed',sum(flag&~cred),'unconfirmed',sum(flag&~ok))
    return mu,sd,w


if __name__=='__main__':
    fit_values=fit(json.loads(Path(sys.argv[1]).read_text()))
    for a,b in zip(fit_values,(APPROACH_MEAN,APPROACH_SCALE,APPROACH_FIT)):
        assert np.allclose(a,b,atol=1e-7,rtol=0)
    print('Verified the six model inputs and coefficients')

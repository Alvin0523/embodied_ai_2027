"""Reproduce ReleaseLoad from the frozen local development subset.

The only target is finger load above .002 after opening below .001.
Metrics for placement and scores are diagnostics. Neither is an input.
The grouped split withholds all variants from each starting position.
Run this file with the directory of the two observation archives.
"""
import json,sys,numpy as np
from pathlib import Path
import hashlib
O=Path(sys.argv[1])
for filename,required in (('GalBot-jaw-lead-98.json','5cff5d7d03c5500367aafff4c7921ebafe11211b3fe9eeb7fa3fdf189aef2e69'),
         ('GalBot-jaw-rig-98.npz','a354209721705c3c713ce029028ae51cf2b400974756acfd04f0a4514ea2f336')):
    assert hashlib.sha256((O/filename).read_bytes()).hexdigest()==required
A=json.loads((O/'GalBot-jaw-lead-98.json').read_text())
M=np.array([v['moves']for v in A])
M[:,:,[0,1,2,4,5,6]]*=1e3
dp=M[:,:,6]; horiz=np.linalg.norm(M[:,:,4:6],axis=2)
t=np.arange(-32,101,4)
success=np.array([s["seated"]for s in A])
caught=np.array([s["reload"]is not None for s in A])
timeout=np.array([s["timeout"]for s in A])
bad=caught&timeout

data=np.load(O/'GalBot-jaw-rig-98.npz')['obs']
wrist=data[:,:,:3]*1000;cmd=data[:,:,3:6]*1000; angle=data[:,:,6:9]*1000;disp=data[:,:,9:12]*1000
norm=lambda z:np.linalg.norm(z[:,:,:2],axis=2)
dot=lambda a,b:np.sum(a[:,:,:2]*b[:,:,:2],axis=2)
radius=norm(disp)
tang=norm(wrist)
free=norm(cmd)
score=np.array([s['score']for s in A])

from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize
sets=np.array([d['scene']for d in A])
def make(k):
    return np.column_stack([M[:,8,1],M[:,8,0],M[:,8,3],free[:,8],tang[:,8],M[:,k,3],M[:,k,0],dp[:,k],radius[:,k],tang[:,k],free[:,k],np.linalg.norm(angle[:,k,:],axis=1),
          dot(disp,wrist)[:,k]/np.maximum(radius[:,k],1.),
          dot(disp,cmd)[:,k]/np.maximum(radius[:,k],1.),M[:,9,3]-M[:,k,3],
          M[:,k,3]-M[:,k-1,3],dp[:,k]-dp[:,k-1],radius[:,k]-radius[:,k-1]])
def fit(x,y,C=5):
    base=x.mean(0);range_=x.std(0)+1e-7
    feat=np.c_[np.ones(len(x)),np.clip((x-base)/range_,-4,4)]
    term=np.r_[0.,np.ones(x.shape[1])*C]
    def objective(w):
        z=feat@w
        return np.logaddexp(0.,np.where(y,-z,z)).sum()+np.sum(w**2*term)*.5,feat.T@(expit(z)-y)+term*w
    w=minimize(objective,np.zeros(1+x.shape[1]),jac=True,method="L-BFGS-B",options=dict(ftol=1.e-11)).x
    def pred(X):return expit(np.c_[np.ones(len(X)),np.clip((X-base)/range_,-4,4)]@w)
    pred.args=base,range_,w
    return pred
def test(x,y):
 p=np.zeros(len(x))
 for s in np.unique(sets):
    out=sets==s
    p[out]=fit(x[~out],y[~out])(x[out])
 auc=(rankdata(p)[y].sum()/sum(y)-(sum(y)+1)/2)/sum(~y)
 return p,auc
def perf(mask):
 return tuple(int(v.sum())for v in (mask,mask&caught,mask&timeout,mask&success,mask&(score==13)))

k=11
cos=dot(wrist,cmd)/np.maximum(tang*free,.01)
elig=(M[:,8,1]<=25)& (radius[:,k]<45)&(radius[:,k]>3)&(M[:,k,3]>.01)&(M[:,k,3]<.95)&(M[:,k,0]>1)& (M[:,k,0]<42)&(tang[:,k]>10)&(free[:,k]>16)&(cos[:,k]>.7)&(M[:,k-1,3]-M[:,k,3]>.08)

assert all(s['reload']is None or s['reload']>12 for s in A)
x=make(k);v=fit(x,caught)
out=[np.asarray(u).round(11).tolist()for u in v.args]
if __name__=='__main__':
    print('mean, scale, coefficients',json.dumps(out))
    held,auc=test(x,caught)
    print('n, reloaded, start-held-out ROC AUC',len(A),sum(caught),auc)
    print('fitted, held-out (alarms, reloaded, timeout, seated, perfect)',
          perf(elig&(v(x)>=.65)),perf(elig&(held>=.65)))

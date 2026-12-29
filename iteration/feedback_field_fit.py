"""Fit sensor-driven, mode-conditioned movement primitives using TRAIN episodes.

Learn a continuous joint distribution of physical observations and next command.
The phase used to align training observations is marginalized by the policy.
Checkpoints contain population moments and regression coefficients only.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
D=Path('out/recheck/field')
def project(t):
    a=t[...,:18].reshape(t.shape[:-1]+(2,9))
    return np.concatenate([(a[...,:3]-.21*a[...,3:6]).reshape(t.shape[:-1]+(6,)),a[...,3:].reshape(t.shape[:-1]+(12,))*.066,t[...,18:20],t[...,20:22]*.31],axis=-1)

def motion(r):
    return np.c_[r[:,3:25],r[:,25:]]

def train(mode,n=20):
    data=np.load(D/'expert.npz')
    allrows=data['x'];labels=data['labels']
    # Use demonstrations with a sustained lid rise that precedes acquisition.
    ids=np.flatnonzero((labels[:,9]==mode)&(labels[:,2]>105)&(labels[:,4]<labels[:,5]-8)&
          (labels[:,2]+48<labels[:,3])&(labels[:,3]+32<labels[:,4]))
    assert len(ids)>=30
    landmarks=labels[ids,2:5]
    a,b,c=np.median(landmarks,axis=0)
    breaks=np.array([0,a-52,a-22,a,a+32,b,c])
    t=np.arange(0,c+1,2.)
    group=[]
    for i,(aa,bb,cc) in zip(ids,landmarks):
        j,l=labels[i,-2:];ep=allrows[j:j+l]
        clock=np.interp(t,breaks,[0,aa-52,aa-22,aa,aa+32,bb,cc])
        # Align by demonstrated motor progress in each subinterval.
        r=motion(ep)
        position=project(r[:,:22])
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(gaussian_filter1d(position,2.,axis=0),axis=0),axis=1))]
        arc+=ep[:,0]*.0015
        dist=np.interp(t,breaks,np.interp([0,aa-52,aa-22,aa,aa+32,bb,cc],ep[:,0],arc))
        mapped=np.interp(dist,arc,ep[:,0])
        u=.28*clock+.72*mapped
        group.append(interp1d(ep[:,0],r,axis=0)(u))
    pop=np.stack(group)
    assert np.isfinite(pop).all()
    # Keep a coherent coordination style without selecting a single demonstration.
    relative=np.ones(len(t));relative[(t>=a-54)&(t<=a+34)]=2.6
    desc=(project(pop[:,:,:22])*relative[None,:,None]).reshape(len(ids),-1)
    costs=cdist(desc,desc)
    center=np.argmin(np.sort(costs,axis=1)[:,1:n].mean(1))
    sel=np.argsort(costs[center])[:n]
    x=pop[sel]
    # Robust kernel average for a local Gaussian model. The action is
    # learned as a displacement from measured state to preserve contact lag.
    obs=gaussian_filter1d(np.mean(x[:,:,:22],axis=0),1.,axis=0)
    lag=x[:,:,22:40]-x[:,:,:18]
    proposal=obs[:,:18]+gaussian_filter1d(np.mean(lag,axis=0),1.,axis=0)
    ctrl=gaussian_filter1d(np.mean(x[:,:,40:],axis=0),1.45,axis=0)
    # Base action head predicts a local velocity. The feedback head receives
    # the learned expected pose and its conditional dispersion.
    p=project(x[:,:,:22])
    sigma=np.std(p,axis=0)
    # Fit an RBF kernel rather than storing demonstration frames.
    axis=np.linspace(0.,1.,len(t))
    centers=np.linspace(0.,1.,int(c/4))
    basis=np.exp(-.5*((axis[:,None]-centers[None,:])*(len(centers)-1)/1.3)**2)
    basis/=basis.sum(1,keepdims=True)
    outputs=np.c_[obs,proposal,ctrl,sigma]
    W=np.linalg.solve(basis.T@basis+.00005*np.eye(len(centers)),basis.T@outputs)
    error=np.abs((basis@W-outputs)[:,:22])
    print('style',mode,'pool',len(ids),'support',n,'mean projection error',error.mean().round(6),'max',error.max().round(5),flush=True)
    assert error.mean()<.002
    token=dict(mode=mode,support=n,kind='train',W=W,centers=centers,points=len(t),
               source_index=str(data['index']))
    np.savez(D/f'style-{mode}-{n}.npz',**token)
    np.savez(D/f'calibration-{mode}-{n}.npz',ids=ids[sel],times=breaks,dispersion=sigma)
if __name__=='__main__':
    for k in (0,3,1,2):
        for n in (16,36):train(k,n)

"""CPU analysis of an invertible base velocity representation.

Only the three body coordinates change. Affine normalization follows this
coordinate transform. The fourth wheel basis coordinate stays independent.
No stop label, thresholding, command scaling at runtime or action override.
"""
import csv, json
from pathlib import Path
import numpy as np
import torch
from generalist_codec import accepted, encode, decode
from generalist_codec_audit import train_rows,load,save,ROOT
from generalist_codec_tracks import odometry
from geometry import fk,mat

G=Path('out/recheck/generalist')
DEV=Path('out/recheck/night-generalist-dev/94639')
CANDIDATES=[('linear',0.,0.),('asinh',.01,0.),('asinh',.03,0.),('asinh',.10,0.),
            ('rational',.005,.025),('rational',.01,.04),('rational',.01,.06),('rational',.02,.06)]
def warp(v,kind='rational',s=.01,a=.04):
    """Odd monotone expansion of small values before training normalization."""
    assert v.shape[-1]==3
    if kind=='linear':return v
    assert s>0 and a>=0
    if kind=='asinh':return torch.asinh(v/s)
    if kind!='rational':raise ValueError(kind)
    return v+a*v/(s+v.abs())
def unwarp(w,kind='rational',s=.01,a=.04):
    """Exact inverse on real body commands, after undoing normalization."""
    assert w.shape[-1]==3
    if kind=='linear':return w
    assert s>0 and a>=0
    if kind=='asinh':return s*torch.sinh(w)
    if kind!='rational':raise ValueError(kind)
    y=w.double()
    b=s+a-y.abs()
    return (2*s*y/((b.square()+4*s*y.abs()).sqrt()+b)).to(w.dtype)
def profile(v):
    assert v.ndim==2 and v.shape[1]==3
    x=v.numpy()
    speed=np.linalg.norm(x,axis=1)
    xy=np.linalg.norm(x[:,:2],axis=1)
    s=speed<1.e-4
    m=speed>.1
    return dict(n=len(x),mean=x.mean(0,dtype='d'),sd=x.std(0,dtype='d'),
                axis_abs=np.quantile(abs(x),[.1,.25,.5,.75,.9,.99,1],axis=0),
                thresholds={str(t):int((speed<t).sum()) for t in (1.e-8,1.e-6,1.e-4,.001,.01,.02,.05,.1,.2,.5)},
                exact_zero=int((speed==0).sum()),exact_zero_by_axis=(x==0).sum(0),moving=int(m.sum()),
                xy_moving_mps=np.quantile(xy[m],[.1,.5,.9,.99]),yaw_moving_abs=np.quantile(abs(x[m,2]),[.1,.5,.9,.99]),
                moving_abs_channels=np.quantile(abs(x[m]),[.1,.5,.9,.99],axis=0))
def td(path):return torch.load(path,weights_only=True,mmap=True,map_location='cpu')
def sample_data():
    train=[];windows=[];examples=[]
    for index,row in enumerate(train_rows()):
        i=int(row['episode'])
        _,a,_,_=load(row)
        u=torch.from_numpy(a)
        v=accepted(u)[:,16:].clone()
        t=td(G/'tracks-v1'/'train'/f'{i:03}.pt')
        assert t['split']=='train' and t['action_hash']==row['action_hash']
        assert not t['feedback'][0].any() and torch.equal(t['feedback'][1:,16:],v[:-1])
        d=td(G/'aligned-v1'/f'{i:03}.pt')
        assert not d['dev'].any()
        w=v[d['ix'][:,None]+torch.arange(16)]
        assert torch.equal(w,d['target'][:,:,18:21])
        train.append(v);windows.append(w.flatten(0,1));examples.append(u[::53].clone())
        if index%200==0:print('TRAIN',index+1,flush=True)
    return torch.cat(train),torch.cat(windows),torch.cat(examples)

def deviation(err):
    xy=err[:,:2].norm(dim=1)
    yaw=err[:,2].abs()
    mag=err.norm(dim=1)
    return dict(n=len(err),mae=err.abs().mean(0),rmse=err.square().mean(0).sqrt(),
                xy_mae=float(xy.mean()),yaw_mae=float(yaw.mean()),
                mixed_mean=float(mag.mean()),mixed_mse=float(mag.square().mean()),
                mixed_p50_p90_p99=np.quantile(mag.numpy(),[.5,.9,.99]))
def grouped(pred,y,active):
    err=pred-y
    return {name:deviation(err[group]) for name,group in active.items()}

def dev():
    runs=[]
    for path in sorted(DEV.glob('*/predictions.npz')):
        name=json.loads((path.parent/'summary.json').read_text())['name']
        with np.load(path) as x:
            assert len(np.unique(x['episode']))==49
            p=torch.tensor(x['code'][:,:4,18:21].copy())
            t=torch.tensor(x['target'][:,:4,18:21].copy())
            assert torch.isfinite(p).all() and p.shape==t.shape
            if runs:assert torch.equal(t,ref)
            else:ref=t
            runs.append((name,p))
    assert len(runs)==8
    return runs,ref

def evaluate(allv,win,rows):
    prior=td(G/'aligned-v1'/'stats.pt')
    sd=prior['sd'][18:21]
    assert torch.allclose(sd,win.std(0))
    runs,y=dev()
    true=y.flatten(0,1)
    value=true.norm(dim=1)
    groups={'static':value<1.e-4,'creep':(value>=1.e-4)&(value<.02),
            'slow':(value>=.02)&(value<=.1),'moving':value>.1}
    predictions=[]
    measured={}
    for name,p in runs:
        f=p.flatten(0,1)
        measured[name]=grouped(f,true,groups)
        predictions.append(f)
    pred=torch.cat(predictions)
    targets=true.repeat(len(runs),1)
    masks={name:k.repeat(len(runs)) for name,k in groups.items()}
    perturb=(pred-targets)/sd
    results=[]
    for kind,s,a in CANDIDATES:
        args=(kind,s,a)
        w=warp(win,*args)
        mu=w.mean(0);sigma=w.std(0)
        raw=warp(allv,*args)
        orig=encode(rows)
        z=orig.clone()
        z[:,18:21]=unwarp(((warp(z[:,18:21],*args)-mu)/sigma)*sigma+mu,*args)
        restored=decode(z)
        diff=(restored[:,16:]-rows[:,16:]).abs().max()
        assert float(diff)<3.e-6
        rerr=(unwarp(raw,*args)-allv).abs().max()
        assert float(rerr)<2.e-6
        # This is a sensitivity calculation, not a model or a deployment transform.
        # Carry over each observed signed dimensionless dev residual to each coordinate system.
        prox=unwarp(warp(targets,*args)+perturb*sigma,*args)
        metrics=grouped(prox,targets,masks)
        at=torch.tensor([0.,.001,.01,.10,.25,.50,1.0])[:,None].repeat(1,3)
        if kind=='linear':jac=torch.ones_like(at)
        elif kind=='asinh':jac=(s*s+at.square()).sqrt()
        else:jac=1./(1.+a*s/(s+at.abs()).square())
        results.append(dict(kind=kind,s=s,a=a,train_mu=mu,train_sd=sigma,full_mean=raw.mean(0),full_sd=raw.std(0),
                        max_wheel_error=diff,max_velocity_error=rerr,inv_derivative_per_normalized_unit=jac*sigma,
                        metrics=metrics))
        print('PROXY',kind,s,a,'static/moving mean errors',*[round(metrics[k]['mixed_mean'],5) for k in ('static','moving')])
    return dict(dev_measured=measured,representation_sensitivity=results,
       normalized_reference='Original 802 training episodes, 165913 cached starts x16. Full-frame statistics reported separately.',
       derivative_speeds=[0.,.001,.01,.10,.25,.50,1.],
       caveat='Same signed normalized errors from eight frozen checkpoints applied to alternative target representations. This sensitivity model does not predict the error distribution after training.')

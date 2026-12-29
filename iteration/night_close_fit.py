"""Fit a relative base path and a wrist-approach template on training episodes.

The target is a wheel-command proxy to the approach before final left wrist
descent. The selected model is frozen before development predictions.
"""
import json
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation as Rotation
from night_close_data import OUT,ROUTE,STROKE

torch.set_num_threads(2)


def features(tips,rot):
    return np.concatenate([tips[...,1,:],tips[...,0,:],rot[...,1,:3,0],rot[...,0,:3,0]],axis=-1)


def rotate(x,a):
    c,s=np.cos(a),np.sin(a)
    return np.stack([c*x[...,0]-s*x[...,1],s*x[...,0]+c*x[...,1]],-1)


def fit(x,y,method):
    if method=='median':
        return dict(method=method,template=np.median(y,axis=0).tolist())
    if method=='orbit':
        bearing=np.arctan2(x[:,1],x[:,0])
        offset=y[:,:,:2]-x[:,None,:2]
        local=rotate(offset,-bearing[:,None])
        return dict(method=method,relative=np.median(local,axis=0).tolist(),
                    yaw=np.median(y[:,:,2],axis=0).tolist())
    n={'tip':3,'hands':6,'pose':12}[method]
    center=np.median(x[:,:n],0)
    scale=np.maximum(np.std(x[:,:n],axis=0),.025)
    data=((x[:,:n]-center)/scale).clip(-2.,2.)
    design=np.c_[data,np.ones(len(data))]
    # Trim extreme trajectory labels using training marginals only.
    lower,upper=np.quantile(y,[.025,.975],axis=0)
    labels=np.clip(y,lower,upper).reshape(len(y),-1)
    coef=np.linalg.solve(design.T@design+np.diag([35.]*n+[0.]),design.T@labels)
    return dict(method=method,center=center.tolist(),scale=scale.tolist(),coef=coef.tolist())


def predict(model,x):
    method=model['method']
    if method=='median':
        return np.repeat(np.array(model['template'])[None],len(x),axis=0)
    if method=='orbit':
        bearing=np.arctan2(x[:,1],x[:,0])
        xy=rotate(np.array(model['relative'])[None],bearing[:,None])+x[:,None,:2]
        result=np.zeros((len(x),len(ROUTE),3))
        result[:,:,:2]=xy-xy[:,:1]*(1.-ROUTE)[None,:,None]
        result[:,:,2]=model['yaw']
        return result
    n=len(model['center'])
    inputs=((x[:,:n]-model['center'])/model['scale']).clip(-2.,2.)
    return (np.c_[inputs,np.ones(len(inputs))]@model['coef']).reshape(len(x),len(ROUTE),3)


def quality(diff):
    end_m=np.linalg.norm(diff[:,-1,:2],axis=-1)
    route_m=np.linalg.norm(diff[:,:,:2],axis=-1).mean(1)
    ang=np.abs(diff[:,-1,2])
    # Error utility in metres. A radian is costed at the 0.5 m working reach.
    loss=.5*end_m+.5*route_m+.5*ang
    return dict(n=len(diff),mean_loss_m=float(np.mean(loss)),
                median_endpoint_m=float(np.median(end_m)),p90_endpoint_m=float(np.percentile(end_m,90)),
                median_route_m=float(np.median(route_m)),median_yaw_deg=float(np.degrees(np.median(ang))))


def pick(x,y,tr,dev):
    folds=np.random.default_rng(1122).permutation(len(tr))%5
    checks={}
    for method in ('median','orbit','tip','hands','pose'):
        err=np.zeros_like(y[tr])
        for k in range(5):
            active=tr[folds!=k]
            held=tr[folds==k]
            model=fit(x[active],y[active],method)
            err[folds==k]=predict(model,x[held])-y[held]
        checks[method]=quality(err)
    best=min(checks,key=lambda name:checks[name]['mean_loss_m'])
    selected=fit(x[tr],y[tr],best)
    report=dict(training_cv=checks,selected=best,development=quality(predict(selected,x[dev])-y[dev]),
                median_development=quality(predict(fit(x[tr],y[tr],'median'),x[dev])-y[dev]))
    return selected,report


class Side(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.SiLU(),nn.Conv2d(8,16,3,2,1),
                nn.SiLU(),nn.Conv2d(16,16,3,2,1),nn.SiLU(),nn.Flatten(),
                nn.Linear(16*3*4,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,images):
        x=images.reshape(-1,1,24,32)
        return self.net((x.float()-150.)/80.)[:,0]


def fit_side(gray,tr,dev):
    im=torch.nn.functional.avg_pool2d(torch.from_numpy(gray).float().reshape(-1,1,96,128),4)
    im=im.reshape(len(gray),4,24,32)
    order=np.random.default_rng(3239).permutation(tr)
    pick=order[100:]
    cal=order[:100]
    torch.manual_seed(923)
    model=Side()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    data=im[pick].reshape(-1,24,32)
    label=torch.tensor([0.,0.,1.,1.]).repeat(len(pick))
    for k in range(520):
        idx=torch.randint(len(data),(80,))
        x=torch.roll(data[idx],(int(torch.randint(-1,2,())),int(torch.randint(-2,3,()))),(1,2))
        loss=nn.functional.binary_cross_entropy_with_logits(model(x),label[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        p=model(im[cal]).sigmoid().numpy().reshape(-1,4)
        threshold=float(max(.5,np.quantile(p[:,:2].max(1),.95)))
        d=model(im[dev]).sigmoid().numpy().reshape(-1,4)
    torch.save(dict(weights=model.state_dict(),threshold=threshold),OUT/'side.pt')
    return dict(train=len(pick),cal=len(cal),threshold=threshold,dev=len(dev),
        early_matches=int(np.sum(np.max(d[:,:2],axis=1)>=threshold)),
        approach_matches=int(np.sum(np.max(d[:,2:],axis=1)>=threshold)),
        both_approach=int(np.sum(np.min(d[:,2:],axis=1)>=threshold)))


def register(x,route,center):
    aligned=route.copy()
    delta=x[:,:2]-rotate(center,route[:,-1,2])-route[:,-1,:2]
    delta*=np.minimum(1.,.15/(np.linalg.norm(delta,axis=1,keepdims=True)+1.e-8))
    aligned[:,:,:2]+=np.clip((ROUTE-.65)/.35,0.,1.)[None,:,None]*delta[:,None,:]
    return aligned


def registration_cv(x,y,tr,selected):
    folds=np.random.default_rng(1122).permutation(len(tr))%5
    mask=np.isin(tr,selected)
    errors={}
    for k in range(5):
        train=tr[folds!=k]
        preview=tr[mask&(folds!=k)]
        test=tr[folds==k]
        center=np.median(rotate(x[preview,:2]-y[preview,-1,:2],-y[preview,-1,2]),axis=0)
        route=predict(fit(x[train],y[train],'pose'),x[test])
        for name,prediction in [('pose',route),('registered',register(x[test],route,center))]:
            errors.setdefault(name,np.zeros_like(y[tr]))[folds==k]=prediction-y[test]
    return {n:dict(all=quality(d),press=quality(d[mask])) for n,d in errors.items()}


def main():
    z=np.load(OUT/'side-data.npz')
    ids=z['ep']
    tr,dev=np.flatnonzero(~z['dev']),np.flatnonzero(z['dev'])
    assert len(tr)==686 and len(dev)==44 and not set(ids[tr])&set(ids[dev])
    x=features(z['tip'][:,0],z['rot'][:,0])
    y=z['pose'][:,:len(ROUTE)]
    model,metrics=pick(x,y,tr,dev)
    print('path',metrics,flush=True)
    fit_ids=json.loads((OUT.parent/'intent-close/intent.json').read_text())['episodes']
    selected=tr[np.isin(ids[tr],fit_ids)]
    assert len(selected)==len(fit_ids)==66
    landmark=rotate(x[selected,:2]-y[selected,-1,:2],-y[selected,-1,2])
    center=np.median(landmark,0)
    tolerance=np.quantile(abs(landmark-center),.90,axis=0)
    metrics['registration_cv']=registration_cv(x,y,tr,selected)
    metrics['registered_dev']=quality(register(x[dev],predict(model,x[dev]),center)-y[dev])
    print('registration',center,tolerance,metrics['registered_dev'],flush=True)
    # Robust full-arm templates, with the original weak press phase separately
    # anchored by its selected train-only family. No individual demonstration replay.
    tip=np.median(z['tip'][selected],axis=0)
    rot=z['rot'][selected]
    orientation=np.stack([[Rotation.from_matrix(rot[:,j,k]).mean().as_quat()
                for k in range(2)] for j in range(rot.shape[1])])
    cap=np.percentile(z['movement'][tr],50,axis=0)
    info=dict(route=model,landmark=center.tolist(),tolerance=tolerance.tolist(),tip=tip.tolist(),orientation=orientation.tolist(),
              fractions=ROUTE.tolist(),stroke_frames=STROKE.tolist(),cap=cap.tolist(),
              frames=float(np.median(z['frames'][tr])),train_ids=ids[tr].tolist())
    (OUT/'route.json').write_text(json.dumps(info,allow_nan=False)+'\n')
    metrics['side']=fit_side(z['gray'],tr,dev)
    metrics.update(train_count=len(tr),dev_ids=ids[dev].tolist(),press_train_ids=fit_ids,
        caveat='Relative legacy wheel-command integral and weak phase frames. No FK base truth or task score.')
    print('camera',metrics['side'],flush=True)
    (OUT/'validation.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()


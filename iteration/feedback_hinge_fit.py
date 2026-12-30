"""Train a whole-body press conditioned on side-approach geometry.

The clock is inferred offline from changes in the recorded lid joint. Only
relative robot poses, pooled regression weights and bounds go to the client.
"""
import json,numpy as np
from pathlib import Path
from g1_world_codec import observe
from scipy.spatial.transform import Rotation as R
D=Path('out/recheck/field')
z=np.load(D/'lid-contact-TRAIN.npz')
n=len(z['ep'])
q=z['body'][:,1:]
w=z['wrist'][:,1:]
r=z['quat'][:,1:]
_,B=observe(q,w,r)
frame=B[...,:3,:3];root=B[...,:3,3]
A=R.from_quat(r.reshape(-1,4)).as_matrix().reshape(*r.shape[:-1],3,3)*[1.,-1.,-1.]
tip=w-.21*A[...,0]
origin=z["fixture"]
rel=tip-origin[:,None,None,:]
angle=z['angle']
yaw=np.arctan2(frame[...,1,0],frame[...,0,0])
t=z['t']-z['offset'][:,None]
at=46
base=root[...,:2]-origin[:,None,:2]
goal=rel[:,at,0]
mask=(np.abs(yaw[:,at])<.36)&(base[:,at,0]<-.57)&(base[:,at,0]>-1.05)&(angle[:,at]>1.27)&(goal[:,1]>.355)&(goal[:,1]<.61)&(np.abs(goal[:,0])<.41)
close=np.linalg.norm(base[:,at,:]-np.array([-.82,.10]),axis=1)
qprev=z['quat'][:,0,1];ref=z['wrist'][:,0,1]-.21*R.from_quat(qprev).as_matrix()[:,:,0]
offset=ref[:,2]-origin[:,2]
print('mask',sum(mask),'prior height',np.percentile(offset[mask],[10,50,90]).round(3))

# Open left hand, same side of the fixture, coherent hand and base reach.
valid=mask&(base[:,at,1]<.27)&(base[:,at,1]>-.18)&(q[:,at,65]<.5)
use=valid&(base[:,66,1]-base[:,at,1]<-.04)&(rel[:,66,0,1]<rel[:,at,0,1]-.07)
assert use.sum()>90 and origin.shape[1]==3
print('family',valid.sum(),'coupled',use.sum(),flush=True)
# Match precontact, onset, partial depressions and the terminal retreat.
# Contact progress is normalized by actual hinge motion for supervision.
st=np.array([31,36,41,44,46,48,51,54,56,66,67,68,69,70,72,73,74,75,76,77])
U=np.flatnonzero(use)
# Express both arm and body in the centered sensor frame.
hand=rel[U][:,st,0]
body=base[U][:,st]
head=yaw[U][:,st]
Q=A[U][:,st,0]
cmd=z['action'][U,1:,:7][:,st]
FK=frame[U][:,st]
command=R.from_quat(cmd[...,3:].reshape(-1,4)).as_matrix().reshape(len(U),len(st),3,3)
u=cmd[...,:3]-.21*command[...,0]
c=body.copy()
desired=(FK@u[...,None])[...,0]+root[U][:,st]-origin[U,None]
over=desired-hand
quat=FK@command
# Targets are observed pose, controller lead and wrist orientation.
y=np.concatenate([body,head[...,None],hand,over,quat[:,:,:,:2].reshape(len(U),len(st),6)],-1)
assert y.shape[-1]==15 and np.isfinite(y).all()
x=y[:,0,:6]
def fit(tr,choice):
    lo,hi=np.quantile(y[tr],[.12,.88],axis=0)
    target=y[tr].clip(lo,hi)
    center=np.median(x[tr],axis=0)
    scale=np.maximum(.035,np.std(x[tr],axis=0))
    design=np.clip((x-center)/scale,-1.8,1.8)
    if choice=='body':design[:,3:]=0
    med=np.median(target,axis=0)
    residual=(target-med).reshape(len(target),-1)
    a=design[tr]
    coef=np.linalg.solve(a.T@a+np.eye(6)*45,a.T@residual)
    if choice=='fixed':coef*=0.
    pred=med+(design@coef).reshape(len(x),len(st),15)
    return dict(weight=coef.tolist(),mu=center.tolist(),scale=scale.tolist(),median=med.tolist(),
          choice=choice),pred
ids=z['ep'][U]
print('per-phase relative state',np.median(y[:,[0,4,10,13],:9],axis=0).round(3))
def stat(v):return np.percentile(np.linalg.norm(v,axis=-1),[50,90])
cv={}
for choice in ('fixed','body','hands'):
    pred=np.zeros_like(y)
    for fold in range(5):
        test=(ids%5)==fold
        pred[test]=fit(~test,choice)[1][test]
    residual=pred[:,3:14]-y[:,3:14]
    cv[choice]=np.round(1e3*np.r_[stat(residual[...,:2]),stat(residual[...,3:6])],2).tolist()
print('held-out body and tip mm, median and p90',cv)
choice=min(cv,key=lambda s:sum(cv[s]))
model=fit(np.ones(len(ids),bool),choice)[0]
# Estimate the open-jaw release response over all 683 TRAIN windows.
wc=z['action'][:,1:,7:10]
lag=w[:,:,1]-((frame@wc[...,None])[...,0]+root)
post=tip[:,2,1,2]-tip[:,0,1,2]
first=(tip[:,1,1,2]-tip[:,0,1,2])
release=dict(n=n,withdraw=float(np.median(post)),initial=float(np.median(first)),
             lag=float(-np.median(lag[:,1,2])),ticks=int(round(np.median(z['t'][:,1])*50/30)))
assert .01<release['withdraw']<.05 and .01<release['lag']<.05
result=dict(split='train',episodes=len(ids),total=n,folds=5,eval_mm=cv,model=model,
            mount_height=float(np.median(offset[use])),release=release,
            speed_m_per_frame=float(np.median(np.linalg.norm(np.diff(body[:,3:10],axis=1),axis=2))))
print(choice,'release response',release,'mount height',result['mount_height'])
payload=json.dumps(result,allow_nan=False,indent=2)
path=D/'hinge-v1.json'
assert not path.exists() or path.stat().st_size==0
with path.with_suffix('.incomplete').open('x') as f:f.write(payload)
path.with_suffix('.incomplete').replace(path)

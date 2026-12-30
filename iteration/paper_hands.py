"""Test predictability of bilateral hand trajectories before training a larger policy."""
from pathlib import Path
from progress_watch import O,atomic
from geometry import base,fk
from ground_data import load,mark
import csv,json,numpy as np,torch
import torch.nn.functional as F
torch.set_num_threads(5)
S=Path('out/paper-check')
J=Path('out/joint-pilot/features')
rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split'] in ('train','dev')]
assert len(rows)==851 and len({r['episode'] for r in rows})==851
proj=torch.randn(2048,96,generator=torch.Generator().manual_seed(513))/2048**.5
def relative(q,a,t):
    # FK in the moving base, rotated into the base frame at t with commanded odometry.
    # No measured world-frame base pose is present in the demonstrations.
    time=t[:,None]+torch.arange(0,91,10)
    end=int(time.max())
    v=base(a[:end])
    yaw=F.pad((v[:,2]/50).cumsum(0),(1,0));c,s=yaw.cos(),yaw.sin()
    rot=torch.eye(3)[None].repeat(len(yaw),1,1)
    rot[:,0,0]=c;rot[:,1,0]=s;rot[:,0,1]=-s;rot[:,1,1]=c
    walk=F.pad((rot[:-1,:,:2]@v[:,:2,None]).squeeze(-1).cumsum(0)/50,(0,0,1,0))
    w=fk(q[time.flatten()])[:,0].reshape(len(t),10,2,4,4)
    pos=rot[time,None]@w[...,:3,3:]+walk[time,None,:,None]
    R=rot[time,None]@w[...,:3,:3]
    T=R[:,:1].transpose(-2,-1)
    delta=T@(pos-pos[:,:1])
    D=T@R
    assert float(delta[:,0].abs().max())<.0001 and (D[:,0]-torch.eye(3)).abs().max()<1e-4
    return torch.cat([delta.squeeze(-1),D[...,:2,:].flatten(-2)],-1).flatten(1)
def row(r):
    ep=int(r['episode'])
    f=torch.load(J/f'{ep:03}.pt',weights_only=True,map_location='cpu',mmap=True)
    _,a,q=load(ep)
    g=mark(a)[2]
    # Sampling uses the demonstration's close for offline window selection only.
    eligible=f['ix'][(f['ix']>=40)&(f['ix']+90<len(q))]
    anchors=(g+torch.arange(-180,61,12))
    t=eligible[(anchors[:,None]-eligible[None]).abs().argmin(1)].unique()
    assert len(t)>=10
    j=torch.searchsorted(f['ix'],t)
    hist=(t[:,None]+torch.tensor([-40,-30,-20,-10,0])).clamp_min(0)
    k=(hist[:,:,None]-f['ix'][None,None]).abs().argmin(-1)
    assert (f['ix'][k]<=t[:,None]).all() and torch.equal(j,k[:,-1])
    q=torch.from_numpy(q);a=torch.from_numpy(a)
    assert torch.allclose(q[t],f['raw'][j])
    def robot(ids):
        b=q[ids];h=fk(b)[:,0,:,:3,:].flatten(1)
        return torch.cat([b,h,base(a[ids-1]),a[ids-1,14:16]],1)
    cur=robot(t)
    old=robot(hist[:,:4].flatten()).reshape(len(t),4,-1)
    unique,inverse=k.unique(return_inverse=True)
    img=f['vl'][unique][f['image'][unique].bool()].reshape(len(unique),3,64,2048).float().mean(2)@proj
    frame=img[inverse]
    latest=frame[:,-1].flatten(1)
    return cur,latest,(cur[:,None]-old).flatten(1),(frame[:,-1:]-frame[:,:4]).flatten(1),relative(q,a,t),torch.full_like(t,ep),torch.full_like(t,int(r['split']=='dev')),torch.full_like(t,int(r['batch'])),t-g
def main():
    vals=[]
    for i,r in enumerate(rows):
        if (S/'STOP').exists() or Path('out/approach-study/STOP').exists():return
        vals.append(row(r))
        if i%100==0:print('processed',i,flush=True)
    q,v,h,d,y,ep,dev,b,off=map(torch.cat,zip(*vals));del vals
    tr=dev==0;test=dev==1
    assert len(ep[tr].unique())==802 and len(ep[test].unique())==49
    def norm(a):
        u=((a-a[tr].mean(0))/a[tr].std(0).clamp_min(1e-4)).clamp(-6,6)
        return u/u[tr].square().sum(1).mean().sqrt().clamp_min(.001)
    q,v,h,d=map(norm,(q,v,h,d))
    out=dict(train=802,dev=49,training_windows=int(tr.sum()),dev_windows=int(test.sum()),scope='Training and development only. Wrist FK with commanded base displacement. Ten targets 0 to 1.8 s, reported error excludes time zero. History uses up to 40 earlier steps, with nearest cached images. Offset from close selects windows, never enters the features.',methods={})
    scores={}
    def rotations(x):
        u,w=x[...,3:6],x[...,6:9];u=F.normalize(u,dim=-1)
        n=F.normalize(torch.linalg.cross(u,w),dim=-1)
        return torch.stack([u,torch.linalg.cross(n,u),n],-2)
    for name,features in [('state',[q]),('state_rgb',[q,v]),('state_rgb_state_history',[q,v,h]),('both_histories',[q,v,h,d])]:
        x=torch.cat(features,1)
        X=x[tr].double();Y=y[tr].double();mu=Y.mean(0)
        w=torch.linalg.solve(X.T@X+torch.eye(X.shape[1])*len(X)*.0003,X.T@(Y-mu))
        pred=(x[test].double()@w+mu).float().reshape(-1,10,2,9)[:,1:]
        ref=y[test].reshape(-1,10,2,9)[:,1:]
        err=(pred[...,:3]-ref[...,:3]).norm(dim=-1)*1000
        angle=(((rotations(pred)*rotations(ref)).sum((-1,-2))-1)/2).clamp(-1,1).acos().rad2deg()
        assert torch.isfinite(err).all() and torch.isfinite(angle).all()
        scores[name]=torch.stack([err[ep[test]==j].mean() for j in ep[test].unique()])
        def mean(a,mask=None):
            if mask is None:mask=torch.ones_like(b[test],dtype=torch.bool)
            vals=[a[(b[test]==k)&mask].mean() for k in range(1,5)]
            assert torch.stack(vals).isfinite().all()
            return float(torch.stack(vals).mean())
        out['methods'][name]=dict(mm=mean(err),degrees=mean(angle),mm_at_200ms=mean(err[:,0]),mm_at_1s=mean(err[:,4]),mm_at_1800ms=mean(err[:,-1]),right_mm_at_200ms_near_close=mean(err[:,0,1],off[test].abs()<=32),left_mm=mean(err[:,:,0]),right_mm=mean(err[:,:,1]))
    for k,err in scores.items():out['methods'][k]['better_vs_current']=int((err<scores['state_rgb']).sum())
    atomic(O/'GalBot-paper-hands.json',json.dumps(out,indent=2))
    print(out,flush=True)
if __name__=='__main__':main()

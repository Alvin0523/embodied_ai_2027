"""Offline paired 1-second lookahead tests on unseen demonstrations. No simulator scoring inputs."""
from pathlib import Path
from progress_watch import O,atomic
from geometry import base, fk
from ground_data import load
import csv, json, torch, time
root=Path('out/joint-pilot/features')
records=[x for x in csv.DictReader(open('out/anchor-check/manifest.csv')) if x['split'] in ('train','dev')]
assert len(records)==851 and len(set(r['episode'] for r in records))==851
torch.set_num_threads(5)
proj=torch.randn(2048,128,generator=torch.Generator().manual_seed(912))/2048**.5
def displacement(v,earliest,last):
    yaw=(v[:,2]/50).cumsum(0)
    yaw=torch.cat((torch.zeros(1),yaw))
    c,s=yaw[:-1].cos(),yaw[:-1].sin()
    x,y=v[:,0],v[:,1]
    walk=torch.stack((x*c-y*s,x*s+y*c),1).cumsum(0)/50
    walk=torch.cat((torch.zeros(1,2),walk))
    dx,dy=(walk[last]-walk[earliest]).unbind(1)
    a=yaw[earliest]
    return torch.stack([dx*a.cos()+dy*a.sin(),dy*a.cos()-dx*a.sin(),yaw[last]-a],1)
def one(r):
    ep=int(r['episode'])
    d=torch.load(root/f'{ep:03d}.pt',weights_only=True,map_location='cpu',mmap=True)
    assert (d['episode']==ep).all()
    _,a,_=load(ep)
    act=torch.from_numpy(a)
    mask=(d['ix']%12==0)&(d['ix']<=348)
    t=d['ix'][mask]
    assert torch.equal(t,torch.arange(len(t))*12)
    assert torch.allclose(d['y'][mask,0],act[t])
    q=d['raw'][mask];pose=fk(q)[:,0,:,:3,3].flatten(1)
    prev=d['prev'][mask][:,[0,1,2,7,8,9]].clone()
    prev[0]=pose[0]
    v=base(act)
    now=torch.cat([q,pose,prev,prev-pose,(t==0).float()[:,None],torch.cat([v.new_zeros(1,3),v[t[1:]-1]])],1)
    z=d['vl'][mask][d['image'][mask].bool()].reshape(len(t),3,64,2048).float()
    img=(z.mean(2)@proj).flatten(1)
    j=(torch.arange(len(t))-4).clamp_min(0)
    h=torch.cat([now-now[j],displacement(v,t[j],t)],1)
    goal=displacement(v,t,t+50)
    return [now,img,h,img-img[j],goal,torch.full_like(t,ep),torch.full_like(t,int(r['batch'])),torch.full_like(t,int(r['split']=='dev')),t]
L=[]
for n,r in enumerate(records):
    L.append(one(r))
    if n%100==0:print(n,flush=True)
s,v,h,d,y,ep,b,split,t=map(torch.cat,zip(*L));del L
tr=split==0;dev=~tr
assert len(ep[tr].unique())==802 and len(ep[dev].unique())==49
def norm(x):
    z=((x-x[tr].mean(0))/x[tr].std(0).clamp_min(1e-4)).clamp(-6,6)
    return z/z[tr].square().sum(1).mean().sqrt().clamp_min(.001)
s,v,h,d=map(norm,(s,v,h,d))
out=dict(train_windows=int(tr.sum()),dev_windows=int(dev.sum()),training_episodes=802,development_episodes=49,horizon=50,comparison={})
per={}
for name,arrays in [('state',[s]),('state_rgb',[s,v]),('robot_history',[s,h]),('rgb_robot_history',[s,v,h]),('both_histories',[s,v,h,d])]:
    x=torch.cat(arrays,1)
    u=x[tr].double();target=y[tr].double();mu=target.mean(0)
    w=torch.linalg.solve(u.T@u+torch.eye(u.shape[1])*len(u)*.0003,u.T@(target-mu))
    pred=(x[dev].double()@w+mu).float()
    delta=pred-y[dev]
    err=delta[:,:2].norm(dim=1)*100
    angular=delta[:,2].abs().rad2deg()
    assert torch.isfinite(err).all()
    by=[float(err[b[dev]==k].mean()) for k in range(1,5)]
    per[name]=torch.stack([err[ep[dev]==e].mean() for e in ep[dev].unique()])
    out['comparison'][name]=dict(cm_by_batch=by,cm_equal_batch=sum(by)/4,cm_pooled=float(err.mean()),yaw_deg=float(angular.mean()),cm_first_3s=float(err[t[dev]<150].mean()))
for name,x in per.items():
    out['comparison'][name]['episodes_better_than_rgb']=int((x<per['state_rgb']).sum())
print(out,flush=True)
atomic(O/'GalBot-approach-memory.json',json.dumps(out,indent=2))

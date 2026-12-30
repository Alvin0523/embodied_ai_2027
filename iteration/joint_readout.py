"""Paired diagnostic only. Can frozen visual tokens predict motion beyond robot state?"""
import torch, csv, json, sys, os
from pathlib import Path
from geometry import fk,base
from progress_watch import O,atomic
J=Path('out/joint-pilot')
pool=sys.argv[1]
assert pool in ('pilot96','alltrain')
N=96 if pool=='pilot96' else 802
rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='dev' or (r['split']=='train' and (pool=='alltrain' or r['pool']=='pilot96'))]
assert len(rows)==N+49 and len(set(r['episode'] for r in rows))==len(rows)
projection=torch.randn(2048,256,generator=torch.Generator().manual_seed(912))/2048**.5
chunks=[]
for i,row in enumerate(rows):
    d=torch.load(J/'features'/('%03d.pt'%int(row['episode'])),weights_only=True,map_location='cpu',mmap=True)
    assert (d['episode']==int(row['episode'])).all()
    take=(d['ix']<=350)|(d['offset'].abs()<=16)
    mask=d['image'][take].bool()
    assert (mask.sum(1)==192).all()
    vis=(d['vl'][take][mask].reshape(len(mask),3,64,2048).float().mean(2)@projection).flatten(1)
    q=d['raw'][take];prev=d['prev'][take][:,[0,1,2,7,8,9]].clone()
    pose=fk(q)[:,0,:,:3,3].flatten(1)
    reset=d['ix'][take]==0
    prev[reset]=pose[reset]
    x=torch.cat([q,pose,prev,prev-pose,reset.float()[:,None]],1)
    y=d['y'][take,:4]
    target=torch.cat([base(y).mean(1)[:,:2],y[:,:,7:10].mean(1)-pose[:,3:],(y[:,:,15:16]<0).float().mean(1)],1)
    chunks.append((x,vis,target,d['offset'][take].abs()<=16,torch.full_like(reset,row['split']=='dev'),torch.full((len(x),),int(row['batch']))))
    if i%40==0:print(i,row['episode'],flush=True)
s,v,y,near,dev,batch=map(torch.cat,zip(*chunks))
out=dict(training=N,dev=49)
for phase,keep in [('approach',~near),('grasp',near)]:
    tr=keep&~dev; val=keep&dev
    out[phase]=dict(train_windows=int(tr.sum()),dev_windows=int(val.sum()))
    def norm(x):
        z=((x-x[tr].mean(0))/x[tr].std(0).clamp_min(1e-4)).clamp(-6,6)
        return z/(z[tr].square().sum(1).mean().sqrt()+1e-8)
    a,b=norm(s),norm(v)
    # Same image representation with shuffled scene assignments within batch and phase.
    wrong=b.clone()
    for m in [tr,val]:
        for k in range(1,5):
            sub=m&(batch==k)
            wrong[sub]=b[sub].roll(int(sub.sum())//2,0)
    for name,x in [('state',a),('irrelevant',torch.cat([a,wrong],1)),('aligned',torch.cat([a,b],1))]:
        u=x[tr].double();t=y[tr].double()
        mean=t.mean(0)
        w=torch.linalg.solve(u.T@u+torch.eye(u.shape[1])*(len(u)*.0003),u.T@(t-mean))
        pred=(x[val].double()@w+mean).float()
        diff=pred-y[val]
        e=torch.stack([diff[:,:2].norm(dim=1),diff[:,2:5].norm(dim=1)*1000,((pred[:,5]>.5)!=(y[val,5]>.5)).float()],1)
        by=[e[batch[val]==k].mean(0) for k in range(1,5)]
        assert torch.isfinite(torch.stack(by)).all()
        out[phase][name]=dict(zip(['base_xy','right_mm','close_error'],torch.stack(by).mean(0).tolist()))
print(out,flush=True)
atomic(O/f'GalBot-vision-readout-{N}.json',json.dumps(out,indent=2))

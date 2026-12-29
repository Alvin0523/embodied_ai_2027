"""Compact spatial and motion features for a separate learned approach expert."""
from pathlib import Path
import os,csv,torch,json
from geometry import base,encode,fk
from ground_data import load,mark
D=Path('out/approach-study/front')
def projection():
    return torch.randn(2048,64,generator=torch.Generator().manual_seed(933))/2048**.5
def visual(vl,image,proj):
    z=vl[image.bool()].reshape(len(vl),3,64,2048).float()
    head=z[:,0].reshape(len(vl),2,4,2,4,2048).mean((2,4)).flatten(1,2)
    return (torch.cat([head,z[:,1:].mean(2)],1)@proj).flatten(1)
def odom(a):
    v=base(a)
    yaw=torch.cat((v.new_zeros(1),(v[:,2]/50).cumsum(0)))
    c,s=yaw[:-1].cos(),yaw[:-1].sin()
    x,y=v[:,0],v[:,1]
    xy=torch.cat([v.new_zeros(1,2),torch.stack((x*c-y*s,x*s+y*c),1).cumsum(0)/50])
    return torch.cat([xy,yaw[:,None]],1)
def state(poses,ix):
    now=poses[ix]
    return torch.cat([now]+[now-poses[(ix-t).clamp_min(0)] for t in (12,36,72)],1)
def one(ep):
    d=torch.load(Path('out/joint-pilot/features')/f'{ep:03d}.pt',weights_only=True,map_location='cpu',mmap=True)
    assert (d['episode']==ep).all()
    _,a,_=load(ep)
    start,peak,g,_=mark(a)
    a=torch.from_numpy(a)
    sel=(d['ix']%12==0)&(d['ix']<=min(384,g-16))
    t=d['ix'][sel]
    assert torch.equal(t,torch.arange(len(t))*12)
    y=d['y'][sel]
    assert torch.allclose(y[:,0],a[t])
    pos=odom(a)
    vis=visual(d['vl'][sel],d['image'][sel],projection())
    arm=fk(d['raw'][sel])[:,0,:,:3,3].flatten(1)
    # Dense driving context from earlier commands only. Labels come from future targets.
    return dict(vis=vis,arm=arm,body=state(pos,t),target=torch.cat([encode(y,None,'absolute6')[...,:18],base(y),y[...,14:16].sign()],2),ix=t,episode=d['episode'][sel],goal=pos[t+36]-pos[t],handoff=(t>=start-48).float())
def cache():
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split'] in ('train','dev')]
    assert len(rows)==851
    parts=[]
    for i,r in enumerate(rows):
        b=one(int(r['episode']))
        b['dev']=torch.full_like(b['ix'],r['split']=='dev',dtype=torch.bool)
        parts.append(b)
        if i%100==0:print('Encoded',i,flush=True)
    data={k:torch.cat([d[k] for d in parts]) for k in parts[0]}
    assert all(torch.isfinite(v).all() for v in data.values())
    for dev,count in [(False,802),(True,49)]:assert data['episode'][data['dev']==dev].unique().numel()==count
    tmp=D/'cache.tmp'
    torch.save(data,tmp); tmp.replace(D/'cache.pt')
    print('Saved',len(data['ix']),'windows',flush=True)
if __name__=='__main__':cache()

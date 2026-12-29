"""Keep the old-part skill separate. Spatial wrist tokens, gripper, lid lift and first pickup only."""
import torch,csv
from front_data import D,Path,odom,state,projection,load,mark,fk,encode,base
I=D/'inside'
def features(vl,image,proj):
    z=vl[image.bool()].reshape(len(vl),3,2,4,2,4,2048).float()
    return (z.mean((3,5))@proj).flatten(1)
def one(ep,proj):
    d=torch.load(Path('out/joint-pilot/features')/f'{ep:03d}.pt',weights_only=True,map_location='cpu',mmap=True)
    assert (d['episode']==ep).all()
    _,a,_=load(ep)
    start,peak,g,release=mark(a)
    a=torch.from_numpy(a)
    # Exclude every later interaction, including release into the packing box.
    sel=(d['ix']>=72)&(d['ix']<=min(g+70,release-16))
    t=d['ix'][sel];y=d['y'][sel]
    assert torch.allclose(y[:,0],a[t])
    pos=odom(a);w=fk(d['raw'][sel])[:,0]
    vis=features(d['vl'][sel],d['image'][sel],proj)
    arm=torch.cat((w[:,:,:3,3].flatten(1),w[:,:,:2,:3].flatten(1)),1)
    # Coarse supervision inferred from human wrist height and gripper commands.
    phase=(t>=start-32).long()+(t>=peak).long()+(t>=g).long()
    return dict(vis=vis,arm=arm,body=state(pos,t),target=torch.cat([encode(y,None,'absolute6')[...,:18],base(y),y[...,14:16].sign()],2),ix=t,episode=d['episode'][sel],offset=t-g,phase=phase)
def cache():
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split'] in ('train','dev')]
    assert len(rows)==851
    parts=[];proj=projection()
    for i,r in enumerate(rows):
        b=one(int(r['episode']),proj)
        b['dev']=torch.full_like(b['ix'],r['split']=='dev',dtype=torch.bool)
        parts.append(b)
        if i%100==0: print('Encoded',i,flush=True)
    data={k:torch.cat([d[k] for d in parts]) for k in parts[0]}
    assert all(torch.isfinite(v).all() for v in data.values())
    for dev,count in [(False,802),(True,49)]:assert data['episode'][data['dev']==dev].unique().numel()==count
    tmp=I/'cache.tmp'
    torch.save(data,tmp); tmp.replace(I/'cache.pt')
    print('Saved',len(data['ix']),'windows',flush=True)
if __name__=='__main__':cache()

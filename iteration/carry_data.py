"""Align three camera views, GR00T tokens and robot state from grasp to release."""
from front_data import *
from ground_data import CAMS,cv2,np,sys,record
from landing_frames import frames,small
R=Path('out/carry')
J=Path('out/joint-pilot')
def arm_state(raw):
    w=fk(raw)[:,0]
    return torch.cat([w[:,:,:3,3].flatten(1),w[:,:,:2,:3].flatten(1)],1)
def prepare(ep):
    split=record(ep)['split']
    assert split in ('train','dev')
    p=R/'cache'/f'{ep:03d}.pt'
    if p.exists():return
    d=torch.load(J/'features'/p.name,weights_only=True,map_location='cpu',mmap=True)
    _,act,_=load(ep)
    g,r=mark(act)[2:]
    a=torch.from_numpy(act)
    ix=d['ix']
    sel=(ix>=g)&(ix<=r+12)
    t=ix[sel]
    assert (t[0]==g and (d['episode']==ep).all() and torch.equal(d['y'][sel,0],a[t]))
    f=J/'frames'/p.with_suffix('.npz').name
    with np.load(f) as q:assert np.array_equal(q['ix'],ix.numpy())
    n=int(torch.where(sel)[0][-1])+1
    img=np.stack([np.stack([cv2.resize(small(v),(80,60),interpolation=cv2.INTER_AREA) for v in frames(f,c,n)[sel[:n].numpy()]]) for c in CAMS],1)
    vis=visual(d['vl'][sel],d['image'][sel],projection())
    y=d['y'][sel]
    prev=encode(a[t-1],None,'absolute6')[...,:18]
    pos=odom(a[g:])
    body=state(pos,t-g)
    future=torch.minimum(t+40,torch.full_like(t,r))
    future=(future.clamp_max(len(a)-1))
    goal=torch.cat([pos[future-g]-pos[t-g],encode(a[future],None,'absolute6')[...,:6]-prev[:,:6]],1)
    b=dict(im=torch.from_numpy(img),vis=vis,arm=arm_state(d['raw'][sel]),prev=prev,body=body,
           target=torch.cat([encode(y,None,'absolute6')[...,:18],base(y),y[...,14:16].sign()],2),
           ix=t,episode=d['episode'][sel],dev=torch.full_like(t,split=='dev',dtype=torch.bool),
           delta=t-g,remaining=r-t,goal=goal)
    tmp=p.with_suffix('.tmp')
    torch.save(b,tmp);tmp.replace(p)
if __name__=='__main__':
    cv2.setNumThreads(1)
    files=sorted((J/'frames').glob('[0-9][0-9][0-9].npz'))
    assert len(files)==851
    for n,f in enumerate(files[int(sys.argv[1])::8]):
        if (R/'STOP').exists():break
        prepare(int(f.stem))
        if n%10==0:print(n,f.stem,flush=True)
    print('Done',flush=True)

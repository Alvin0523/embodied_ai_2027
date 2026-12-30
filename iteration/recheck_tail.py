"""Extract late demonstration windows with inferred grip boundaries. Never touch sealed episodes."""
from wipe_data import *
from ground_data import load
from recheck_dagger import R
def extract(p):
    with np.load(p) as z:
        ep,v,dev=[int(z[q]) for q in ('episode','v','dev')]
    assert record(ep)['split']==('dev' if dev else 'train')
    _,a,raw=load(ep)
    edges=np.flatnonzero(np.diff(np.r_[False,a[v:,15]<0,False])).reshape(-1,2)+v
    # Last low right grasp with a substantial lift and release, followed by both fingers open.
    hits=[(i,j) for i,j in edges if 120<=j-i<=740 and len(a)-j>=125 and i>v+30 and a[i,9]<1.145 and a[i:j,9].max()-a[i,9]>.22 and a[j,9]>a[i,9]+.06]
    if not hits or a[-1,15]<0 or a[-1,14]<0:return
    i,j=hits[-1]
    if len(a)-j>1100 or np.ptp(a[j:,2])<.075:return
    d=torch.load(Path('out/joint-pilot/features')/f'{ep:03d}.pt',mmap=True,map_location='cpu',weights_only=True)
    ix=d['ix'];sel=torch.where((ix>=max(v,i-208))&(ix+16<=len(a))&(ix>=25))[0]
    t=ix[sel];phase=(t>=i).long()+(t>=j).long()
    if any((phase==k).sum()<2 for k in range(3)):return
    y=d['y'][sel].float()
    assert torch.allclose(torch.tensor(a)[t],y[:,0])
    prev=d['prev'][sel].float()
    assert torch.allclose(prev,torch.tensor(a)[t-1])
    x=state(d['raw'][sel].float(),prev)
    hist=torch.cat([x[:,:6]-state(torch.tensor(raw)[t-h],prev)[:,:6] for h in [12,24]],1)
    image=visual(d['vl'][sel],d['image'][sel],projection())
    targets=torch.cat([encode(y,None,'absolute6')[...,:18],base(y),y[...,14:16]],2)
    return dict(x=torch.cat([image,x,hist,prev[:,14:16]],1),y=targets,idx=t,stage=phase,ep=torch.full_like(t,ep),dev=torch.full_like(t,dev,dtype=torch.bool))
def main(k):
    rows=[]
    files=sorted(Path('out/finish/cache').glob('???.npz'))[k::12]
    for p in files:
        if (R/'STOP').exists():return
        v=extract(p)
        if v:rows.append(v)
    data={key:torch.cat([q[key] for q in rows]) for key in rows[0]}
    print(k,len(files),len(rows),data['x'].shape,flush=True)
    dst=R/'tail'/f'{k:02}.pt'
    torch.save(data,dst.with_suffix('.tmp'));dst.with_suffix('.tmp').replace(dst)
if __name__=='__main__':main(int(sys.argv[1]))

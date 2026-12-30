"""Densify late contact targets from the nonsealed recheck-tail manifest.

Only demonstrated joint measurements through the current step and commands
strictly preceding it enter features. Event times serve as targets only.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from frontier_late_cache import R, O, split_ids
from ground_data import record, load
from geometry import encode, base, fk


def allowed():
    allowed={}
    for i in range(12):
        part=torch.load(R/'tail'/f'{i:02}.pt',weights_only=True,map_location='cpu')
        for ep in part['ep'].unique().tolist():
            keys=part['dev'][part['ep']==ep].unique().tolist()
            assert len(keys)==1 and ep not in allowed
            allowed[ep]=bool(keys[0])
    assert len(allowed)==730 and {ep for ep,b in allowed.items() if b}==set(split_ids())
    return sorted(allowed.items())


def episode(item):
    ep,dev=item
    assert record(ep)['split']==('dev' if dev else 'train')
    with np.load('out/finish/cache/%03d.npz'%ep) as z:
        assert int(z['episode'])==ep and bool(z['dev'])==dev
        v=int(z['v'])
    _,a,q=load(ep)
    edges=np.flatnonzero(np.diff(np.r_[False,a[v:,15]<0,False])).reshape(-1,2)+v
    # Same weak replacement boundaries as recheck_tail.extract().
    hits=[(i,j) for i,j in edges if 120<=j-i<=740 and len(a)-j>=125 and i>v+30
          and a[i,9]<1.145 and a[i:j,9].max()-a[i,9]>.22 and a[j,9]>a[i,9]+.06]
    i,j=hits[-1]
    assert v>25 and a[v,15]>=0 and a[i-1,15]>=0 and a[j-1,15]<0 and a[j,15]>=0
    # End slice includes late holds after release to measure extra closing commands.
    return ep,dev,v,int(i),int(j),a[v-25:],q[v-25:]


def features(q,prev):
    """Past-only features from wrist FK and the preceding commanded wrist and base."""
    observed=fk(q)[:,0,:,:3,3].flatten(1)
    xyz=encode(prev,None,'absolute6')[:,:18]
    motion=torch.cat([observed,xyz[:,:6]],1)
    idx=torch.arange(24,len(prev))
    history=[motion[idx]-motion[idx-d] for d in (3,6,12,24)]
    return torch.cat([observed[idx],xyz[idx],xyz[idx,:6]-observed[idx],
                      base(prev[idx]),*history],1)


def main():
    torch.set_num_threads(1)
    O.mkdir(exist_ok=True)
    items=allowed()
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,(ep,dev,v,i,j,a,q) in enumerate(pool.map(episode,items)):
            # Use documented 30 Hz stream. Current t=26 is first after sponge release.
            t=torch.arange(26,len(a)-3)
            now=torch.from_numpy(q[2:-3]);past=torch.from_numpy(a[1:-4])
            x=features(now,past)
            assert len(x)==len(t) and torch.isfinite(x).all()
            if n<3:
                # Prefix invariance under a cut halfway through the trajectory.
                cut=len(now)//2
                assert torch.allclose(x[:cut-24],features(now[:cut],past[:cut]),atol=1e-5)
            rows.append(dict(ep=ep,dev=dev,v=v,i=i,j=j,x=x,
                             prev=torch.from_numpy(a[t.numpy()-1,15]<0),
                             block=torch.from_numpy(a[t.numpy()[:,None]+np.arange(4),15].mean(1)<0)))
            if n%100==0:print('prepared',n,flush=True)
    assert len(rows)==730
    print('examples',sum(len(r['x']) for r in rows),flush=True)
    torch.save(rows,O/'grip-windows.pt')


if __name__=='__main__':
    main()

"""Deterministic training-only matching of nearby queries. No actor dependencies."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch

MIX=Path('out/recheck/generalist-demo/training-mix')
def tags():
    path=MIX/'queries.npz'
    spec=json.loads((MIX/'cohorts.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
    assert spec['keys']==['episode','ix','left','right','timing','flags']
    with np.load(path,allow_pickle=False) as f:
        blocks=np.split(f['union'],np.cumsum(f['union_len'])[:-1])
        rows={int(i):b for i,b in zip(f['ids'],blocks,strict=True)}
    assert len(rows)==802 and sum(map(len,rows.values()))==366173
    for i,b in rows.items():
        assert np.all(i==b[:,0]) and len(np.unique(b[:,1]))==len(b) and (b[:,1]>=0).all()
    return rows

def partners(v,steady):
    # Disjoint matches in each (episode, index modulo 4) chain. Both
    # examples must have 12 prior ticks available and strict stability.
    ix=np.flatnonzero(steady & (v[:,1]>=12))
    keys=(v[ix,0].astype(np.int64)<<32)+v[ix,1]
    lookup=dict(zip(keys.tolist(),ix.tolist()))
    paired=[]
    for key in sorted(lookup):
        if key in lookup and key+4 in lookup:
            i,j=lookup.pop(key),lookup.pop(key+4)
            assert v[i,3]==v[j,3] and v[j,1]-v[i,1]==4 and v[i,0]==v[j,0]
            paired.append((i,j))
    return torch.tensor(paired,dtype=torch.int64).reshape(-1,2)

def schedule(v,rng,b):
    n=len(v)
    assert b==24
    ids=torch.arange(n)
    steady=(v[:,5]&8)>0
    assert (v[steady,3]<=1).all() and (v[steady,4]==16).all()
    # Four categories use the same total draw budget as the earlier
    # switch-heavy sampling. We still include every real boundary window.
    extra=[]
    for mask,div in ((steady&(v[:,3]==1),18),(steady&(v[:,3]==0),36),
                     ((v[:,5]&2)>0,12),((v[:,5]&1)>0,12)):
        pool=ids[torch.from_numpy(mask)]
        assert len(pool)>0
        extra.append(pool[torch.randint(len(pool),(n//div,),generator=rng)])
    extra=torch.cat(extra)
    pairs=partners(v,steady)
    npair=len(pairs)
    total=n+len(extra)
    nb=(total+b-1)//b
    assert 0<npair<nb
    pairs=pairs[torch.randperm(npair,generator=rng)]
    paired=torch.zeros(n,dtype=torch.bool)
    paired[pairs.flatten()]=True
    assert paired.sum().item()==2*npair
    unmatched=torch.cat((ids[~paired],extra))
    unmatched=unmatched[torch.randperm(len(unmatched),generator=rng)]
    unmatched=torch.cat((unmatched,unmatched[:nb*b-total]))
    loc=torch.randperm(nb,generator=rng)[:npair]
    out=torch.full((nb,b),-1,dtype=torch.int64)
    out[loc,0]=pairs[:,0]
    out[loc,2]=pairs[:,1]
    out[out<0]=unmatched
    assert torch.all(torch.bincount(out.flatten(),minlength=n)>0)
    flags=torch.zeros(nb,dtype=torch.bool)
    flags[loc]=True
    return out,flags

def batch_rows(d,v,rng,b):
    # Validate exact CPU ordering against the GPU feature and target rows.
    # Only the resulting integer draw order and a training loss mask survive.
    y=d['target']
    assert np.array_equal(d['episode'].cpu().numpy(),v[:,0])
    assert np.array_equal(d['ix'].cpu().numpy(),v[:,1])
    assert np.array_equal((d['origin_match']&(d['ix']<=160)).cpu().numpy(),(v[:,5]&2)>0)
    assert np.array_equal(((y[:,3,:6]-y[:,0,:6]).norm(dim=1)>.005).cpu().numpy(),(v[:,5]&1)>0)
    steady=torch.as_tensor((v[:,5]&8)>0,device=y.device)
    assert torch.all(y[steady,:,22]==y[steady,0,22,None])
    assert np.array_equal((y[steady,0,22]>0).cpu().numpy(),v[(v[:,5]&8)>0,3]==1)
    return schedule(v,rng,b)

if __name__=='__main__':
    torch.set_num_threads(1)
    t=tags()
    episodes=sorted(t)
    for seed in (2519,7193):
        g=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(episodes),generator=g).tolist()
        digest=hashlib.sha256()
        n=ex=edges=p=0
        for i in range(12):
            v=np.concatenate([t[episodes[j]] for j in perm[i::12]])
            m,f=schedule(v,g,24)
            z=m.numpy().reshape(-1)
            n+=len(v);ex+=len(z);edges+=int((v[z,3]>=2).sum());p+=int(f.sum())
            digest.update(v[z,:2].astype(np.int64).tobytes())
        print('seed',seed,'windows',n,'examples',ex,'switches',edges,'pairs',p,'digest (i64)',digest.hexdigest())

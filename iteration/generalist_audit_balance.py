"""Independent reconstruction of balanced training order. No model or controller imports."""
from collections import defaultdict
import hashlib
import numpy as np
import torch
from generalist_audit import write,D,read,require
from generalist_audit_strict import checked,MIX
from generalist_audit_overlap import digest_file,OUTPUT
SCHEDULE='iteration/generalist_balance_rows.py'
PIN='9b17987f0e5ee964fd21a1946ae489582948270a6229024eada1c78d62f93515'
def matching(rows,eligible):
    order=np.lexsort((rows[:,1],rows[:,0]))
    free=set(np.flatnonzero(eligible&(rows[:,1]>=12)).tolist())
    later={}
    for i in free:later[int(rows[i,0]),int(rows[i,1])]=i
    pairs=[]
    for i in order:
        if i not in free:continue
        j=later.get((int(rows[i,0]),int(rows[i,1])+4))
        if j is None or j not in free:continue
        free.remove(i);free.remove(j)
        assert rows[i,3]==rows[j,3]
        pairs.append([i,j])
    return np.asarray(pairs,dtype=np.int64)

def independent(segments,seed):
    rng=torch.Generator().manual_seed(seed)
    def perm(n):return torch.randperm(n,generator=rng).numpy()
    shuffle=perm(len(segments))
    draw=hashlib.sha256();mask_sha=hashlib.sha256()
    results={}
    windows=examples=steps=episodes=npair=edges=closed=opened=first=second=0
    for k in range(12):
        rows=np.vstack([segments[j]for j in shuffle[k::12]])
        stable=(rows[:,5]&8)>0
        n=len(rows)
        extras=[]
        for mask,d in ((stable&(rows[:,3]==1),18),(stable&(rows[:,3]==0),36),((rows[:,5]&2)>0,12),((rows[:,5]&1)>0,12)):
            pool=np.flatnonzero(mask)
            extras.append(pool[torch.randint(len(pool),(n//d,),generator=rng).numpy()])
        additions=np.concatenate(extras)
        pairs=matching(rows,stable)
        count=len(pairs)
        pairs=pairs[perm(count)]
        batches=(n+len(additions)+23)//24
        free=np.setdiff1d(np.arange(n),pairs.ravel())
        pool=np.r_[free,additions]
        pool=pool[perm(len(pool))]
        rem=batches*24-2*count-len(pool)
        assert 0<=rem<24
        left=perm(batches)[:count]
        indices=np.full((batches,24),-1,dtype=np.int64)
        indices[np.ix_(left,[0,2])]=pairs
        indices[indices<0]=np.r_[pool,pool[:rem]]
        flagged=np.isin(np.arange(batches),left)
        assert np.min(np.bincount(indices.ravel(),minlength=n))>=1 and np.max(indices)<n
        xy=rows[indices,:2].astype(np.int64)
        assert np.array_equal(xy[flagged,2]-xy[flagged,0],np.tile([0,4],(count,1)))
        assert stable[indices[flagged,0]].all() and stable[indices[flagged,2]].all()
        draw.update(xy.tobytes());mask_sha.update(flagged.tobytes())
        windows+=n;episodes+=len(shuffle[k::12]);steps+=batches;examples+=batches*24;npair+=count
        right=rows[indices,3]
        edges+=int((right>=2).sum())
        closed+=int((stable[indices]&(right==1)).sum())
        opened+=int((stable[indices]&(right==0)).sum())
        first+=int((right[:,::2]>=2).sum());second+=int((right[:,1::2]>=2).sum())
        results[str(k+1)]=dict(windows=windows,episodes=episodes,step=steps,examples=examples,
                  draw=draw.hexdigest(),matched=npair,mask=mask_sha.hexdigest())
    require(episodes==802 and windows==366173 and npair==12855,'unexpected coverage')
    return dict(schedule=results,right_changes=edges,stable_closed=closed,stable_open=opened,
                deterministic_changes=first,noisy_changes=second)

def main():
    torch.set_num_threads(1)
    require(digest_file(SCHEDULE)==PIN,'unreviewed scheduler')
    z,w,_=checked()
    groups=np.split(w,np.flatnonzero(w[:-1,0]!=w[1:,0])+1)
    assert len(groups)==802 and all(x[0,0]<y[0,0]for x,y in zip(groups,groups[1:]))
    expected={2519:'8424892d554101158b163580391fba77e9e3807e26f818494e42bd0af4eae1af',
              7193:'d63040740de32034fe907e652d28bd39c1631324c0f178a42e29f3d7b698c9cb'}
    results={}
    for seed in expected:
        block=independent(groups,seed)
        final=block['schedule']['12']
        print(seed,final,{k:v for k,v in block.items() if k!='schedule'})
        assert final['draw']==expected[seed]
        results[seed]=block
    write('balance-draws.json',dict(source=PIN,metadata=digest_file(OUTPUT),queries=digest_file(MIX),schedules=results))
if __name__=='__main__':main()

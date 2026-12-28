"""Cross-check stable labels independently against the known training edge indices."""
import numpy as np
from generalist_audit_overlap import OUTPUT,INDEX,read,write,BASE,digest_file
from generalist_audit_matching import greedy
MIX=BASE/'generalist-demo/training-mix/queries.npz'
def checked():
    meta=read(MIX.with_name('cohorts.json'))
    assert digest_file(MIX)==meta['sha256']
    with np.load(OUTPUT) as f:z=f['samples']
    with np.load(MIX) as f:w=f['union']
    assert np.array_equal(z[:,:2],w[:,:2])
    edge={d['episode']:d['right']for d in read(INDEX['edges'])['episodes']}
    batches=np.split(z,np.flatnonzero(z[:-1,0]!=z[1:,0])+1)
    masks=[]
    for b in batches:
        e=int(b[0,0]);t=b[:,1]
        switch=np.asarray(edge[e],dtype=int)
        # Reference right changes indexed at the first frame after a switch.
        # For one start t, exclude all switch rows t-12 to t+15 inclusive.
        a=np.searchsorted(switch,t-12)
        c=np.searchsorted(switch,t+16)
        masks.append(a==c)
    steady=np.concatenate(masks)
    assert np.array_equal(steady,(w[:,5]&8)>0)
    assert np.array_equal(z[steady,5],w[steady,3])
    assert np.array_equal(z[:,3],w[:,5]&1)
    assert np.array_equal(z[:,4],(w[:,5]&2)>0)
    assert np.array_equal(z[:,7],(w[:,2:4]>=2).any(1))
    return z,w,steady

def main():
    z,w,steady=checked()
    enough=steady&(z[:,1]>=12)
    z[:,8]=enough&(z[:,5]==1)
    z[:,9]=enough&(z[:,5]==0)
    batches=np.split(z,np.flatnonzero(z[:-1,0]!=z[1:,0])+1)
    vals=[]
    pool=[]
    for b in batches:
        v=b[b[:,8:10].sum(1)>0]
        ids=np.isin(v[:,1]+4,v[:,1])
        pool.append((len(v[ids]),int(v[ids,5].sum())))
        vals.append(greedy(b)['always_steady'])
    total,nclose=np.sum(pool,axis=0).tolist()
    count,c,o,e,*types=np.sum(vals,axis=0).tolist()
    result=dict(windows=len(w),closed=int(z[steady,5].sum()),opened=int((1-z[steady,5]).sum()),
        closed_after12=int(z[:,8].sum()),open_after12=int(z[:,9].sum()),
        pairs=total,pairs_closed=nclose,pairs_open=total-nclose,
        disjoint=count,disjoint_closed=c,disjoint_open=o,episodes=e,source=np.reshape(types,(4,4)).tolist(),
        query_hash=digest_file(MIX))
    assert result['closed']==176972 and result['opened']==112483
    write('balance-strict.json',result)
    print(result)
if __name__=='__main__':main()

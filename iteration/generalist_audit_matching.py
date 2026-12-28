"""Exact query-pair matching on a training-only cache audit."""
import numpy as np
from generalist_audit_overlap import OUTPUT
from generalist_audit import write

def greedy(rows):
    rows=rows[np.argsort(rows[:,1])]
    lookup={int(t):i for i,t in enumerate(rows[:,1])}
    results={}
    for k,mask in [('both_steady',rows[:,11]>0),('always_steady',rows[:,8:10].sum(1)>0),
                   ('prefix_steady',rows[:,12]>0),('no_filter',np.ones(len(rows),dtype=bool))]:
        seen=set()
        found=[]
        for i,t in enumerate(rows[:,1]):
            if not mask[i] or i in seen:continue
            j=lookup.get(int(t)+4)
            if j is None or not mask[j] or j in seen:continue
            seen.update((i,j))
            found.append([i,j])
        selected=np.array(found,dtype=int).reshape(-1,2)
        if len(selected):
            pairs=rows[selected]
            assert np.all(pairs[:,1,1]-pairs[:,0,1]==4)
            sources=np.bincount(pairs[:,0,2]*4+pairs[:,1,2],minlength=16)
            closed=int(pairs[:,0,5].sum())
        else:closed=0;sources=np.zeros(16,dtype=int)
        results[k]=np.r_[len(selected),closed,len(selected)-closed,int(bool(len(selected))),sources]
    return results

def main():
    with np.load(OUTPUT) as f:rows=f['samples']
    batches=np.split(rows,np.flatnonzero(rows[:-1,0]!=rows[1:,0])+1)
    assert len(batches)==802
    info=[greedy(rows) for rows in batches]
    result={}
    for key in info[0]:
        counts=np.stack([r[key]for r in info])
        n,c,o,ep,*types=counts.sum(0).tolist()
        result[key]=dict(pairs=n,closed=c,open=o,episodes=ep,origins=np.reshape(types,(4,4)).tolist(),
               episode_p10_p50_p90=np.percentile(counts[:,0],[10,50,90]).tolist())
        print(key,n,c,o,ep)
    write('balance-disjoint.json',result)

if __name__=='__main__':main()

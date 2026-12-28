"""Independent all-window deduplication, target agreement and coverage of the training split."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from generalist_codec_audit import save
BASE=Path('out/recheck')
ROOT=BASE/'generalist'
SETS=[ROOT,BASE/'night-generalist-dense',BASE/'night-generalist-edges/train',BASE/'night-generalist-approach/train']
def load(path):return torch.load(path,mmap=True,weights_only=True,map_location='cpu')
def main():
    torch.set_num_threads(1)
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='train']
    assert len(rows)==802
    aggregate=[]
    for row in rows:
        i=int(row['episode']);n=int(row['frames']);name=f'{i:03}.pt'
        present=set();total=0;starts=[];obs=[]
        for j,d in enumerate(SETS):
            path=d/'aligned-v1'/name
            if j==3 and not path.exists():continue
            x=load(path)
            assert not x['dev'].any() and (x['episode']==i).all()
            pos=x['ix'].numpy()
            assert np.all(np.diff(pos)>0)
            assert not set(pos)&present,(i,j)
            present.update(pos);total+=len(pos)
            starts.append(pos);obs.append(x['target'].numpy())
        assert len(present)==total
        idx=np.concatenate(starts);y=np.concatenate(obs)
        steps=idx[:,None]+np.arange(16)
        assert steps.min()==0 and steps.max()==n-1
        counts=np.bincount(steps.reshape(-1),minlength=n)
        assert counts.min()>=1
        truth=np.zeros((n,24),np.float32)
        truth[steps]=y
        assert np.isfinite(y).all() and np.array_equal(truth[steps],y)
        prefix=np.bincount(steps[:,:4].reshape(-1),minlength=n)
        transitions=np.flatnonzero((np.diff(truth[:,21:23],axis=0)!=0).any(1))+1
        aggregate.append(dict(episode=i,n=n,unique=total,covered=int((counts>0).sum()),p4=int((prefix>0).sum()),transition=len(transitions),
             transition4=int((prefix[transitions]>0).sum()),full_edge4=int((prefix[transitions]>=4).sum()),max=int(counts.max()),
             early4=int((prefix[:160]>0).sum()),zero=bool(len(starts)==4)))
    total={k:sum(a[k] for a in aggregate)for k in ('n','unique','covered','p4','transition','transition4','full_edge4','zero')}
    total['max_overlaps']=max(a['max'] for a in aggregate)
    total['zero_early4']=sum(a['early4'] for a in aggregate if a['zero'])
    assert total['covered']==4064520 and total['unique']==165913+171431+25292+3537 and total['zero']==131
    print(total,flush=True)
    save('union.json',dict(totals=total,note='All four aligned training caches. P4 indicates command rows seen in the first four positions of any 16-command target, distinct from overall supervision. Equality means all overlapping target vectors were exactly equal.'))
if __name__=='__main__':main()

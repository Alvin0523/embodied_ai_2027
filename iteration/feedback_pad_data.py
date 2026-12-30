"""Gather measured TRAIN whole-body coordination under sustained right-hand load.
No task labels or scored events are used. Extract long, low work intervals after
the first demonstrated carry and preserve an episode identifier for grouped fits.
"""
from feedback_field_data import S,sha,D
import json
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
def main():
    index=S/'train-index.json'
    assert sha(index)=='a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299'
    records=json.loads(index.read_text())['records']
    assert len(records)==802
    m=np.load(D/'expert.npz')['labels']
    data=[];starts=[];count=0;skipped=0
    for i,r in enumerate(records):
        ep=r['source_episode']
        assert r['split']=='train' and ep==m[i,0]
        path=S/'data/chunk-000'/f'episode_{i:06d}.parquet'
        assert sha(path)==r['data_hash']
        z=pq.read_table(path,columns=['observation.state','action'],use_threads=False)
        s=z['observation.state'].combine_chunks().values.to_numpy().reshape(-1,99)
        a=z['action'].combine_chunks().values.to_numpy().reshape(-1,24)
        g,release=m[i,5:7]-m[i,1]
        # Use the first sustained grip exhibiting repeated low workspace motion,
        # allowing short missed grasp attempts between the old part and pad.
        switches=np.flatnonzero(np.diff(np.r_[False,a[:,19]<0,False])).reshape(-1,2)
        p=s[:,86:89]-.21*s[:,89:92]
        center=s[g,86:89]-.26*s[g,89:92]
        candidates=[]
        for start,end in switches:
            if start<=release or end-start<340:continue
            zone=p[start:end,:2]-center[:2]
            low=(np.max(np.abs(zone),axis=1)<.410)&(p[start:end,2]<1.105)&(p[start:end,2]>.76)
            loaded=(s[start:end,69]>.85)&(s[start:end,69]<1.665)
            if (low&loaded).sum()<70:continue
            candidates.append((start,end))
        if not candidates:
            skipped+=1
            continue
        u,v=candidates[0]
        seq=np.arange(u,v,2)
        x=np.c_[seq-u,s[seq,69],s[seq,77:],a[seq]].astype('f')
        data.append(x)
        starts.append([ep,i,u,v,count,len(x),*center])
        count+=len(x)
        if (i+1)%100==0:print('processed',i+1,'found',len(starts),count,flush=True)
    assert len(starts)+skipped==802
    dst=D/'loaded-pad.npz'
    assert not dst.exists()
    tmp=dst.with_suffix('.partial.npz')
    np.savez(tmp,x=np.concatenate(data),episodes=np.array(starts),index=sha(index))
    tmp.replace(dst)
    print('scanned',802,'qualifying',len(starts),'skipped',skipped,count)
if __name__=='__main__':main()

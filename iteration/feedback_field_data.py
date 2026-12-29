"""Matched pose and skill-transition training data. Strict TRAIN only."""
import hashlib,json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from g1_world_codec import observe,encode
ROOT=Path('out/recheck')
D=ROOT/'field'; D.mkdir(parents=True,exist_ok=True)
S=ROOT/'g1-world/train-world'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def xy(a):
    return a[...,20:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],dtype='f')*.25
def main():
    idx=S/'train-index.json';marks=ROOT/'generalist-render/bar-v18/index.json'
    assert sha(idx)=='a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299'
    assert sha(marks)=='0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611'
    cases=json.loads(idx.read_text()); stages=json.loads(marks.read_text())
    assert cases['split']==stages['split']=='train' and cases['episodes']==stages['count']==802
    origin=dict(np.load(ROOT/'claude-evidence/diversity-train.npz'))
    modes=np.load(ROOT/'generalist-audit/opening-modes-train-v18.npz')
    initial,b=observe(origin['q'][:,0],origin['w'][:,0],origin['r'][:,0])
    first=encode(origin['a'][:,0],b)
    converted=[];length=0;keys=[]
    for j,(src,row) in enumerate(zip(cases['records'],stages['records'],strict=True)):
        assert src['source_episode']==row['episode']==modes['episode'][j]==origin['episode'][j]
        assert src['split']==row['split']=='train' and src['source_action_hash']==row['action_hash']
        p=S/'data/chunk-000'/f'episode_{j:06d}.parquet'
        assert sha(p)==src['data_hash']
        tab=pq.read_table(p,columns=['observation.state','action'],use_threads=False)
        s=tab['observation.state'].combine_chunks().values.to_numpy().reshape(-1,99)
        a=tab['action'].combine_chunks().values.to_numpy().reshape(-1,24)
        off=int(src['sensors']['source_offset'])
        assert off in [0,8,9] and np.isfinite(a).all()
        edges=np.flatnonzero(np.diff(np.r_[False,a[:,19]<0,False])).reshape(-1,2)
        g,u=next((k,h) for k,h in edges if h-k>=30)
        lo,mid,end=[int(row[k]) for k in ('onset','mid','stable_tick')]
        # Preserve the nominal reset as one real observation, never zero-fill
        # the missing prefix. Time index is used only to align training labels.
        ts=np.arange(0,u+8,2)
        assert ts[-1]<len(a)
        x=s[ts];y=a[ts];t=ts+off
        if off:
            x=np.vstack([initial[j],x]);y=np.vstack([first[j],y]);t=np.r_[0,t]
        converted.append(np.c_[t,x[:,[65,69]],x[:,77:],y].astype('f'))
        keys.append([row['episode'],off,lo+off,mid+off,end+off,g+off,u+off,
                     row['active'],row['style'],modes['mode'][j],length,len(t)])
        length+=len(t)
        if j%100==0:print(j,length,flush=True)
    out=D/'expert.tmp.npz'
    np.savez(out,x=np.concatenate(converted),labels=keys,index=sha(idx))
    out.replace(D/'expert.npz')
    print('Saved',len(keys),length,flush=True)
if __name__=='__main__':main()

"""Training-only distribution audit for full development-independent curricula.

No development episode or model output is used. Original query indices are
verified against the training coverage manifests. The dense coverage index
is reconstructed from source lengths and disjoint cache indices, even if
feature extraction is still in progress.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from generalist_dense import D,META,ROOT as DENSE,SOURCE,read,cached,sha,digest,hash_index,starts
from generalist_demo_segments import save,atomic

OUT=Path('out/recheck/generalist-demo/training-mix')
STUDY=Path('out/recheck/night-generalist-path-b')
EDGE=Path('out/recheck/night-generalist-edges/train')
APPROACH=Path('out/recheck/night-generalist-approach/train')
LABELS=('steady_open','steady_closed','close','release','multiple')
KEYS=('episode','ix','left','right','timing','flags')


def read_actions(r):
    ep=int(r['episode'])
    h=read(META/f'{ep:03}.json')
    assert h['split']==r['split']=='train'
    f,=(Path(h['path'])/'data').rglob('*.parquet')
    t=pq.read_table(f,columns=['action'],use_threads=False,pre_buffer=False)
    a=t['action'].combine_chunks().values.to_numpy().reshape(-1,20).astype('f',copy=True)
    assert len(a)==int(r['frames']) and digest(a.tobytes())==r['action_hash']
    return a


def classes(closed,ix):
    edges=np.flatnonzero(np.diff(closed))+1
    offsets=np.searchsorted(edges,ix)
    first=np.r_[edges,len(closed)+100][offsets]-ix
    prev=ix-np.r_[-100,edges][offsets]
    count=np.searchsorted(edges,ix+4)-offsets
    cls=np.where(first>=4,closed[ix].astype(int),np.where(closed[ix+3],2,3))
    cls[count>1]=4
    return cls,first,prev,edges


def rows(r,edge,approach,dense):
    ep=int(r['episode'])
    a=read_actions(r)
    n=len(a)
    old=cached(D/f'{ep:03}.pt')
    assert (old['episode']==ep).all() and not old['dev'].any()
    ix=old['ix'].numpy()
    assert edge['split']==dense['split']=='train' and dense['action_hash']==r['action_hash']==edge['action_hash']
    assert hash_index(ix)==edge['old_sha']==dense['old_sha']
    fill,prior=starts(ix,n)
    assert prior==dense['covered_before'] and hash_index(fill)==dense['added_sha']
    add=np.asarray(edge['indices'],np.int64)
    assert hash_index(add)==edge['added_sha']
    app=np.empty(0,dtype=np.int64)
    if approach:
        assert approach['split']=='train' and approach['action_hash']==r['action_hash']
        app=np.asarray(approach['indices'],np.int64)
        assert hash_index(app)==approach['added_sha']
    combined=np.concatenate((ix,add,app,fill))
    assert len(combined)==len(np.unique(combined)) and combined.max()<=n-16
    t=np.arange(n-15)
    l,lt,lp,le=classes(a[:,14]<0,t)
    c,ct,cp,ce=classes(a[:,15]<0,t)
    assert le.tolist()==edge['left'] and ce.tolist()==edge['right']
    xy=torch.from_numpy(a[:,[0,1,2,7,8,9]])
    move=(xy[3:n-12]-xy[:n-15]).norm(dim=1).numpy()>.005
    assert np.isin(a[:,14:16],[-1,1]).all()
    flags=(move.astype(int)+2*((t<=160)&bool(approach))+4*((ct>32)&(cp>32))+
            8*((ct>=16)&(cp>12))+16*(ct>=16)+32*(ct>=4)+64*(lt>=16)+128*(cp<=12))
    values=np.column_stack([np.full_like(t,ep),t,l,c,np.minimum(ct,16),flags]).astype(np.int32)
    return values,values[np.concatenate((ix,add,app))],values[combined],len(ix)


def summary(v):
    timing=v[:,4]
    flags=v[:,5]
    c=v[:,3]
    n=len(v)
    def value(k):return int(k.sum())
    out=dict(n=n,reset=value(v[:,1]==0),right_edges=value(c>=2),any_edges=value((c>=2)|(v[:,2]>=2)),
             right_edge_lags=np.bincount(timing,minlength=17).tolist(),movement=value((flags&1)>0),approach=value((flags&2)>0))
    for k,side in ((2,'left'),(3,'right')):
        out[side]={label:value(v[:,k]==i) for i,label in enumerate(LABELS)}
        assert sum(out[side].values())==n
    for code,name in ((0,'open'),(1,'closed')):
        out[name]={k:value((c==code)&mask) for k,mask in (
            ('stable4',(flags&32)>0),('stable16',(flags&16)>0),('interior',(flags&8)>0),
            ('distant',(flags&4)>0),('upcoming',(flags&16)==0),('recent',(flags&128)>0),
            ('distant_moving',((flags&4)>0)&((flags&1)>0)))}
    return out


def merge(stats):
    if isinstance(stats[0],dict):return {k:merge([x[k] for x in stats]) for k in stats[0]}
    if isinstance(stats[0],list):return np.sum(stats,axis=0).tolist()
    return int(sum(stats))


def build():
    with SOURCE.open() as f:tr=[r for r in csv.DictReader(f) if r['split']=='train']
    assert len(tr)==len(set(r['action_hash'] for r in tr))==802 and sum(int(x['frames']) for x in tr)==4064520
    def index(p):
        x=read(p)['episodes']
        assert all(r['split']=='train' for r in x)
        return {r['episode']:r for r in x}
    edge=index(EDGE/'index.json')
    approach=index(APPROACH/'index.json')
    dense=index(DENSE/'coverage.json')
    assert len(edge)==len(dense)==802 and len(approach)==131
    natural=[];grid=[];old=[];v3=[];union=[]
    for j,r in enumerate(tr):
        ep=int(r['episode'])
        v,x,y,old_n=rows(r,edge[ep],approach.get(ep),dense[ep])
        natural.append(summary(v))
        grid.append(summary(v[::4]))
        old.append(summary(x[:old_n]))
        v3.append(x);union.append(y)
        if j%100==99:print('Verified training sources',j+1,flush=True)
    assert sum(map(len,v3))==194742 and sum(map(len,union))==366173
    base=dict(natural=merge(natural),natural_grid=merge(grid),original=merge(old),
              edge_approach=summary(np.concatenate(v3)),union=summary(np.concatenate(union)))
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/'queries.partial.npz'
    np.savez(tmp,ids=np.array([int(r['episode']) for r in tr]),v3=np.concatenate(v3),union=np.concatenate(union),
             old_len=np.asarray(list(map(len,v3))),union_len=np.asarray(list(map(len,union))))
    tmp.replace(OUT/'queries.npz')
    save(OUT/'cohorts.json',dict(keys=KEYS,stats=base,sha256=sha(OUT/'queries.npz')))
    return v3,union,base


def read_cache():
    z=read(OUT/'cohorts.json')
    assert z['sha256']==sha(OUT/'queries.npz')
    with np.load(OUT/'queries.npz',allow_pickle=False) as f:
        v3=np.split(f['v3'],np.cumsum(f['old_len'])[:-1])
        union=np.split(f['union'],np.cumsum(f['union_len'])[:-1])
        assert len(v3)==len(union)==802
    return v3,union,z['stats']


if __name__=='__main__':
    torch.set_num_threads(1)
    v3,union,base=build()
    for name,z in base.items():print(name,z['n'],z['right'],z['right_edge_lags'][:4])


"""Read disjoint visual caches and attach training-only supervision per observation."""
from pathlib import Path
import json,torch
from generalist_data import D,J,ROOT
from generalist_trajectory_codec import T
R=ROOT.parent
VIEWS=dict(edges=R/'night-generalist-edges',approach=R/'night-generalist-approach',
           dense=R/'night-generalist-dense')
def read(p):return json.loads(p.read_text())
def load(p):return torch.load(p,map_location='cpu',mmap=True,weights_only=True)
def caches(names,dev=False):
    assert len(set(names))==len(names)
    for name in names:
        p=VIEWS[name]
        if name=='dense':
            assert not dev
            index=read(p/'coverage.json')
        else:
            p=p/('evaluation-only' if dev else 'train')
            index=read(p/'index.json')
        yield name,p,{r['episode']:r for r in index['episodes']}

def files(rows,names,dev=False):
    additions=list(caches(names,dev))
    split='dev' if dev else 'train'
    for row in rows:
        assert row['split']==split
        i=int(row['episode'])
        f=f'{i:03}.pt'
        yield row,J/f,D/f,'original'
        for name,p,index in additions:
            if i not in index:
                assert name=='approach'
                continue
            entry=index[i];n=entry['new_windows']
            assert entry['split']==split and entry['action_hash']==row['action_hash']
            if not n:continue
            ready=p/'ready'/f'{i:03}.json'
            if not ready.exists():raise FileNotFoundError(ready)
            r=read(ready)
            assert r['windows']==n and r['episode']==i and min(r['image_tokens_cosine'])>.98
            if 'added_sha' in r:assert r['added_sha']==entry['added_sha']
            for sub in ['features','aligned-v1']:
                a=p/sub/f
                assert a.stat().st_size==r['files'][str(a)]['size']
            yield row,p/'features'/f,p/'aligned-v1'/f,name

def pack(rows,names,dev=False,thin=1,device='cuda',check=False):
    group=list(files(rows,names,dev))
    total=sum(len(load(d)['ix'][::thin]) for _,_,d,_ in group)
    out={};k=0
    last=None
    for row,p,a,name in group:
        i=int(row['episode'])
        if i!=last:
            last=i;seen=set()
            d=load(T/row['split']/f'{i:03}.pt')
            assert d['action_hash']==row['action_hash'] and d['split']==row['split'] and d['episode']==i
        v=load(p);meta=load(a)
        idx=meta['ix']
        assert (meta['episode']==i).all() and (meta['dev']==dev).all()
        assert torch.equal(idx,v['ix']) and torch.equal(meta['episode'],v['episode'])
        assert (v['image'].sum(1)==192).all() and (idx[1:]>idx[:-1]).all()
        assert not seen.intersection(idx.tolist())
        seen.update(idx.tolist())
        ix=idx[::thin]
        part={key:v[key][::thin] for key in ('vl','image','att','state')}
        part.update({key:meta[key][::thin] for key in ('episode','ix','target','context','edge')})
        part.update(future=d['world'][ix],valid=d['mask'][ix],feedback=d['feedback'][ix])
        assert torch.equal(part['feedback'][:,16:19],part['context'][:,95:98])
        if check:
            from generalist_codec import encode
            assert torch.equal(v['raw'][::thin],part['context'][:,18:95])
            assert torch.allclose(encode(v['y'][::thin]),part['target'],atol=1.e-6)
            assert torch.isfinite(part['vl']).all()
        for key,value in part.items():
            if key not in out:out[key]=torch.empty((total,*value.shape[1:]),device=device,dtype=value.dtype)
            assert out[key].dtype==value.dtype
            out[key][k:k+len(ix)].copy_(value)
        k+=len(ix)
    assert k==total
    return out

"""Deterministic training-only sample schedule. No control or training loop.
The original 12,832-row retention is read in place. Only missing focus rows are packed.
"""
import sys,time
import numpy as np
from pathlib import Path
import torch
from generalist_demo_late_v13_train_labels import OUT,sha,read,load,store,digest,LEADS,CATEGORIES
from generalist_late_data import KEEP,KEEP_HASH,FIELDS
from generalist_trajectory_data import files,T
from generalist_codec import encode
from generalist_data import manifest

STEPS=1600
KEEP_N=12832
LABELS=('motion','motion_ok','timing','transition','drift')
POOL=('sponge_grasp','sponge_driving','sponge_transport','sponge_transport','sponge_supported','sponge_release',
      'part_grasp','part_driving','part_transport','part_transport','part_supported','part_release')
def folder(seed):
    assert seed in (2519,7193)
    return OUT/str(seed)
def keydict():
    rows={int(r['episode']):r for r in manifest()if r['split']=='train'}
    assert len(rows)==802 and len(set(r['action_hash'] for r in rows.values()))==802
    return rows
def paired(d):return torch.stack((d['episode'],d['ix']),1).long()

def retained(rows):
    assert sha(KEEP/'index.json')==KEEP_HASH
    v=read(KEEP/'index.json')
    assert v['split']=='train' and v['episodes']==802 and v['keep']==KEEP_N
    keys=[];parts=[]
    for r in v['parts']:
        path=Path(r['path'])
        assert path.parent==KEEP and set(r['episodes'])<=rows.keys()
        d=load(path)
        assert len(d['ix'])==r['n'] and int(d['keep'].sum())==r['keep']
        take=torch.where(d['keep'])[0]
        k=paired(d)[take]
        assert set(k[:,0].tolist())==set(r['episodes'])
        keys.append(k)
        parts.append(dict(path=str(path),sha256=r['sha256'],n=len(take),retain=True))
    keys=torch.cat(keys)
    assert len(keys)==KEEP_N and len(keys.unique(dim=0))==KEEP_N
    assert (keys[:,0].unique(return_counts=True)[1]==16).all()
    return keys,parts

def labels(rows):
    hdr=read(OUT/'labels.json')
    assert hdr['split']=='train' and len(hdr['sources'])==216
    assert all(sha(Path(k))==h for k,h in hdr['inputs'].items())
    assert sha(OUT/'labels.pt')==hdr['labels_sha256']
    z=load(OUT/'labels.pt')
    assert z['split']=='train' and z['categories']==CATEGORIES and z['leads']==LEADS
    assert all(s['split']=='train'and rows[s['episode']]['action_hash']==s['action_hash'] for s in hdr['sources'])
    assert {s['episode']for s in hdr['sources']}==set(z['episode'].tolist())
    return z

def schedule(seed):
    root=folder(seed);rows=keydict()
    old,parts=retained(rows)
    z=labels(rows)
    lookup={tuple(pair):i for i,pair in enumerate(old.tolist())}
    labeled=paired(z)
    pointers=np.asarray([lookup.get(tuple(k),j+KEEP_N)for j,k in enumerate(labeled.tolist())])
    rng=np.random.default_rng(seed+751)
    def balanced(ids,n):
        return np.concatenate([rng.permutation(ids)for _ in range((n-1)//len(ids)+1)])[:n]
    retained_ids=balanced(np.arange(KEEP_N),12*STEPS).reshape(STEPS,12)
    occupied=[set(v)for v in retained_ids.tolist()]
    active=np.empty((STEPS,12),np.int64)
    pools={k:z['course'][:,j].numpy()for j,k in enumerate(CATEGORIES)}
    driving=z['motion'][:,0,:2].norm(dim=1).numpy()>.01
    for prefix in ('sponge','part'):
        pools[prefix+'_driving']=pools[prefix+'_transport']&driving
    edge=z['transition'][:,:4].any(1).numpy()
    for j,group in enumerate(POOL):
        use=pools[group]
        if group.endswith(('_release','_grasp')):
            # Half the boundary draws contain the transition in the executed prefix.
            targets=[(np.arange(start,STEPS,2),np.flatnonzero(use&(edge if start==0 else ~edge)))for start in (0,1)]
        else:targets=[(np.arange(STEPS),np.flatnonzero(use))]
        for ticks,pool in targets:
            assert len(pool)>=128
            for k,r in zip(ticks,balanced(pool,len(ticks)),strict=True):
                for _ in range(32):
                    if pointers[r] not in occupied[k]:break
                    r=rng.choice(pool)
                else:raise ValueError('no disjoint draw')
                active[k,j]=r
                occupied[k].add(pointers[r])
    assert all(len(v)==24 for v in occupied)
    chosen=np.unique(active)
    extra=chosen[pointers[chosen]>=KEEP_N]
    ordered=extra[np.lexsort((z['ix'][extra].numpy(),z['episode'][extra].numpy()))]
    rows_key=torch.cat((old,labeled[ordered]))
    remap=np.zeros(len(labeled),dtype=np.int64)-1
    remap[ordered]=KEEP_N+np.arange(len(ordered))
    retained_overlap=chosen[pointers[chosen]<KEEP_N]
    remap[retained_overlap]=pointers[retained_overlap]
    idx=np.concatenate((retained_ids,remap[active]),1)
    order=np.random.default_rng(seed+860).random((STEPS,2,12)).argsort(-1)
    batches=np.take_along_axis(idx.reshape(STEPS,2,12),order,-1).reshape(STEPS,24)
    keys=rows_key.numpy();n=len(keys)
    assert len(rows_key.unique(dim=0))==n and (np.diff(np.sort(batches,axis=1),axis=1)>0).all()
    assert np.array_equal(np.unique(batches),np.arange(n))
    assert set(keys[batches[:,:12],0].ravel())==set(rows)
    assert len(np.unique(keys[batches[:,12:],0]))==216
    cargo={}
    for k in (*LABELS,'sign'):
        source=z[k]
        out=torch.zeros((n,*source.shape[1:]),dtype=source.dtype)
        out[remap[chosen]]=source[chosen]
        cargo[k]=out
    def signature(x):return digest(keys[x].astype('<i8'))
    keep_draw=signature(batches[:,:12])
    if seed==2519:assert keep_draw=='6197e88ca99456f67c2b2b80d4e43d292bbd8b5592ab406af9e1e99c07541241'
    anchors=batches[:,12::2]
    receipt=dict(draw=signature(batches),keep_draw=keep_draw,focus_draw=signature(batches[:,12:]),seed=seed,
        steps=STEPS,examples=STEPS*24,windows=n,episodes=802,focus_episodes=216,retention=KEEP_N,
        focus_windows=len(chosen),additional=len(ordered),overlap=len(retained_overlap),
        anchored_motion=cargo['motion_ok'][anchors].sum((0,1)).tolist(),
        anchored_first4_edges=int((cargo['transition'][anchors][:,:,:4]&cargo['timing'][anchors][:,:,:4]).sum()),
        pools={k:int(v.sum())for k,v in pools.items()},layout=list(POOL))
    assert min(receipt['anchored_motion'])>2000 and receipt['anchored_first4_edges']>500
    payload=dict(split='train',keys=rows_key,batches=torch.from_numpy(batches),cargo=cargo)
    return payload,receipt,parts

def materialize(rows,expected):
    """Only selected query tokens, never full episodes. CPU memory bounded to one shard."""
    used={};fields={};done=torch.zeros(len(expected),dtype=torch.bool)
    for j,(ep,t) in enumerate(expected.tolist()):used.setdefault(ep,{})[t]=j
    prev=None
    for row,p,g,name in files(rows,['edges','approach','dense']):
        ep=int(row['episode'])
        assert row['split']=='train'
        if ep!=prev:
            tr=load(T/'train'/f'{ep:03}.pt')
            assert tr['action_hash']==row['action_hash'] and tr['split']=='train' and tr['episode']==ep
            prev=ep
        m=load(g);ix=m['ix'];assert (m['episode']==ep).all()and not m['dev'].any()
        chosen=[j for j,t in enumerate(ix.tolist())if t in used[ep]]
        if not chosen:continue
        v=load(p);src=torch.as_tensor(chosen)
        assert torch.equal(ix,v['ix']) and torch.equal(v['episode'],m['episode'])
        t=ix[src];dst=torch.as_tensor([used[ep][u]for u in t.tolist()])
        assert not done[dst].any()
        done[dst]=True
        part={k:v[k][src]for k in ('vl','att','image','state')}
        part.update({k:m[k][src]for k in ('episode','ix','target','context','edge')})
        part.update(feedback=tr['feedback'][t],future=tr['world'][t],valid=tr['mask'][t])
        assert set(part)==set(FIELDS) and torch.equal(v['raw'][src],part['context'][:,18:95])
        assert torch.allclose(encode(v['y'][src]),part['target'],atol=1.e-6)
        assert torch.equal(part['feedback'][:,16:19],part['context'][:,95:98])
        assert (part['image'].sum(1)==192).all()
        for k,a in part.items():
            if k not in fields:fields[k]=torch.empty((len(expected),*a.shape[1:]),dtype=a.dtype)
            assert a.dtype==fields[k].dtype
            fields[k][dst]=a
    assert done.all() and torch.equal(paired(fields),expected)
    assert all(torch.isfinite(v).all() for v in fields.values()if v.dtype.is_floating_point)
    return fields

def prepare(seed):
    assert __debug__
    torch.set_num_threads(2)
    root=folder(seed);root.mkdir(parents=True,exist_ok=True)
    assert not (root/'index.json').exists()
    payload,receipt,parts=schedule(seed)
    print('schedule',receipt,flush=True)
    lp=root/'selection.pt'
    if not lp.exists():store(lp,payload)
    else:
        previous=load(lp)
        assert all(torch.equal(previous[k],payload[k])for k in ('keys','batches'))
        assert all(torch.equal(previous['cargo'][k],v)for k,v in payload['cargo'].items())
    rows=keydict();extra=payload['keys'][KEEP_N:];ids=extra[:,0].unique().tolist();assert len(ids)==216
    start=time.monotonic()
    for part,eps in enumerate(np.array_split(ids,16)):
        expected=extra[torch.isin(extra[:,0],torch.tensor(eps))]
        path=root/f'focus-{part:02}.pt';marker=path.with_suffix('.json')
        if path.exists() and marker.exists():
            info=read(marker)
            assert info['sha256']==sha(path) and torch.equal(paired(load(path)),expected)
        else:
            assert not path.exists()
            windows=materialize([rows[i]for i in eps],expected)
            store(path,windows);del windows
            info=dict(path=str(path),sha256=sha(path),n=len(expected),retain=False)
            store(marker,info)
        parts.append(info)
        print('packed',part,len(expected),round(time.monotonic()-start,2),'s',flush=True)
    assert sum(v['n']for v in parts)==receipt['windows']
    inputs={str(k):sha(k)for k in [KEEP/'index.json',OUT/'labels.pt',OUT/'labels.json',lp,Path(__file__)]}
    store(root/'index.json',dict(split='train',seed=seed,inputs=inputs,parts=parts,receipt=receipt))
    print('PASS',seed,receipt['windows'],flush=True)

def pins(seed=2519):
    p=folder(seed)/'index.json';idx=read(p)
    src={str(f):sha(f)for f in (p,Path('iteration/generalist_demo_late_v13_train_loss.py'),
       Path('iteration/generalist_demo_late_v13_train_labels.py'),Path('iteration/generalist_demo_late_v13_train_batch.py'),
       Path('iteration/generalist_late_data.py'),Path('iteration/generalist_codec_sync_audit.py'))}
    return {**idx['inputs'],**src}
def cache(seed=2519,device='cuda'):
    assert __debug__
    root=folder(seed);idx=read(root/'index.json')
    assert idx['split']=='train' and idx['seed']==seed
    assert all(sha(Path(k))==v for k,v in idx['inputs'].items())
    payload=load(root/'selection.pt')
    keys=payload['keys'];batches=payload['batches'];cargo=payload['cargo'];n=len(keys)
    assert payload['split']=='train' and batches.shape==(STEPS,24)
    assert np.array_equal(torch.unique(batches).numpy(),np.arange(n))
    assert digest(keys[batches].numpy().astype('<i8'))==idx['receipt']['draw']
    ds={};offset=0
    for r in idx['parts']:
        p=Path(r['path'])
        assert p.parent==(KEEP if r['retain']else root) and sha(p)==r['sha256']
        v=load(p)
        ix=torch.where(v['keep'])[0] if r['retain'] else torch.arange(r['n'])
        assert len(ix)==r['n']
        for k in FIELDS:
            t=v[k]
            if k not in ds:ds[k]=torch.empty((n,*t.shape[1:]),dtype=t.dtype,device=device)
            assert ds[k].dtype==t.dtype and ds[k].shape[1:]==t.shape[1:]
            ds[k][offset:offset+len(ix)].copy_(t[ix])
        offset+=len(ix)
    assert offset==n and torch.equal(paired(ds).cpu(),keys)
    assert torch.equal(ds['feedback'][:,16:19],ds['context'][:,95:98])
    m=cargo['timing'].any(1)
    assert torch.equal(ds['target'][:,:,22].cpu()[m],cargo['sign'][m])
    ds.update({'cargo_'+k:cargo[k].to(device)for k in LABELS})
    return ds,batches.to(device),idx['receipt']

if __name__=='__main__':prepare(int(sys.argv[1]) if len(sys.argv)>1 else 2519)

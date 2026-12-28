"""V10 training-only query selection and cache. Retention is identical to V8 by digest."""
from pathlib import Path
import numpy as np
import torch,json,hashlib
from generalist_trajectory_data import load
from generalist_data import manifest,ROOT
from night_start import allowed
R=ROOT.parent
DEST=R/'night-generalist-late-fit'
V8=R/'night-generalist-open'
KEEP=ROOT/'opening-bank-v2'
CLEAR=R/'generalist-render/clearance-v1'
BANK=R/'generalist-render/late-v1/bank'
KEEP_HASH='1d27d5f688b4368ff4ae3be2fde138f28d87e1682f15ce3ae72f12de5ac20b60'
BANK_HASH='e843559389f5f75a8820b6b1246e9913f7d34b4d996cd65bf68e899db4bc5ce6'
FIELDS=('vl','image','att','state','episode','ix','target','context','edge','feedback','future','valid')
GAPS=('clearance','clearance_mask','transfer_mask')
LOAD=('motion','motion_mask','surface_mask')
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def keys(v):return list(zip(v['episode'].tolist(),v['ix'].tolist()))
def build(verify=True):
    assert __debug__ and allowed(DEST) and allowed(ROOT)
    assert sha(KEEP/'index.json')==KEEP_HASH and sha(BANK/'index.json')==BANK_HASH
    a,b=read(KEEP/'index.json'),read(BANK/'index.json')
    assert a['split']==b['split']=='train' and a['episodes']==802 and b['episodes']==216 and a['keep']==12832
    assert b['categories']==['sponge_pick','carry','rim','wipe','return','replacement_pick','placement','closure']
    assert b['faces']==['x-','x+','y-','y+','floor'] and b['leads']==[0,16,48,112,240]
    assert b['n']==15936 and len(a['parts'])==len(b['parts'])==16
    motion=read(DEST/'motion.json')
    assert motion['split']=='train' and motion['episodes']==216 and motion['windows']==b['n']
    for d in [a,b,motion]:
        for f,h in d['files'].items():assert sha(Path(f))==h,f
    t=load(DEST/'held-motion.pt')
    assert t['split']=='train' and t['leads']==(16,48)
    assert t['channels']==('dx_m','dy_m','dz_m','proximity_fraction','tangent_mps','jaw_excursion_rad','slow_fraction')
    assert torch.isfinite(t['motion']).all() and t['motion'].shape==(15936,2,7)
    assert not t['motion'][~t['motion_mask']].any() and (t['surface_mask']<=t['motion_mask']).all()
    mapping={k:j for j,k in enumerate(keys(t))}
    assert len(mapping)==15936
    rows={int(r['episode']) for r in manifest() if r['split']=='train'}
    measured={r['episode']for r in read(CLEAR/'index.json')['records']}
    assert len(rows)==802 and measured<=rows and len(measured)==216
    seen={};layout=[];labels={};late_seen=set()
    for folder,meta in [(KEEP,a),(BANK,b)]:
        for rec in meta['parts']:
            assert allowed(DEST)
            path=Path(rec['path']);assert path.parent==folder
            if verify:assert sha(path)==rec['sha256'],path
            x=load(path);pairs=keys(x)
            assert len(pairs)==rec['n'] and set(x['episode'].tolist())==set(rec['episodes'])
            assert len(set(pairs))==len(pairs) and set(rec['episodes'])<=rows
            assert (x['image'].sum(1)==192).all() and torch.equal(x['feedback'][:,16:19],x['context'][:,95:98])
            assert torch.isfinite(x['target']).all() and torch.isfinite(x['context']).all()
            if folder==KEEP:
                src=torch.where(x['keep'])[0];chosen=[pairs[j]for j in src.tolist()]
                assert len(chosen)==rec['keep'] and not set(chosen).intersection(seen)
            else:
                assert not late_seen.intersection(pairs) and set(rec['episodes'])<=measured
                assert torch.equal(x['held'][:,1],x['clearance_mask'][:,0])
                assert not x['clearance'][~x['clearance_mask']].any()
                assert (x['transfer_mask']<=x['clearance_mask']).all()
                assert (x['selected']<=x['cohort']).all() and (x['selected'][:,1:5].any(1)<=x['held'].any(1)).all()
                late_seen.update(pairs)
                src=torch.tensor([j for j,k in enumerate(pairs) if k not in seen],dtype=torch.long)
                chosen=[pairs[j]for j in src.tolist()]
            start=len(seen)
            seen.update({pair:start+j for j,pair in enumerate(chosen)})
            layout.append((path,src,start))
            if folder==BANK:
                dest=torch.tensor([seen[k]for k in pairs])
                mi=torch.tensor([mapping[k]for k in pairs])
                assert (x['clearance_mask'][:,1:3]<=t['motion_mask'][mi]).all()
                for k in [*GAPS,'selected','face',*LOAD]:
                    v=t[k][mi] if k in LOAD else x[k]
                    if k not in labels:labels[k]=torch.zeros((a['keep']+b['n'],*v.shape[1:]),dtype=v.dtype)
                    labels[k][dest]=v
            del x
    assert set(mapping)==late_seen and set(k for k,_ in seen)==rows and len(seen)<=a['keep']+b['n']
    pairs=torch.tensor(list(seen),dtype=torch.long)
    assert len(torch.unique(pairs[:a['keep'],0]))==802
    assert (torch.unique(pairs[:a['keep'],0],return_counts=True)[1]==16).all()
    fields={k:v[:len(seen)] for k,v in labels.items()}
    assert fields['selected'].sum(0).tolist()==b['selected']
    assert fields['surface_mask'].sum(0).tolist()==motion['proximity']
    return dict(layout=layout,pairs=pairs,labels=fields,n=len(seen),measured=sum(e in measured for e,_ in seen))
def cache(m):
    ds={}
    for path,src,start in m['layout']:
        assert allowed(DEST) and allowed(ROOT)
        d=load(path)
        for k in FIELDS:
            v=d[k]
            if k not in ds:ds[k]=torch.empty((m['n'],*v.shape[1:]),dtype=v.dtype,device='cuda')
            assert v.dtype==ds[k].dtype and v.shape[1:]==ds[k].shape[1:]
            ds[k][start:start+len(src)].copy_(v[src])
        del d
    assert torch.equal(torch.stack((ds['episode'],ds['ix']),1).cpu(),m['pairs'])
    ds.update({k:m['labels'][k].cuda()for k in (*GAPS,*LOAD)})
    return ds
def matched(m,seed,steps,device='cpu'):
    assert seed in (2519,7193) and steps==1600
    rng=np.random.default_rng(seed+751)
    def balanced(ids,n):
        assert len(ids)>=64
        return np.concatenate([rng.permutation(ids) for _ in range((n-1)//len(ids)+1)])[:n]
    keep=balanced(np.arange(12832),12*steps).reshape(steps,12)
    assert len(np.unique(keep))==12832
    labels=m['labels']
    chosen=labels['selected'].numpy();f=labels['face'].numpy()
    surface=labels['surface_mask'][:,0].numpy()
    speed=labels['motion'][:,0,4].numpy();slow=labels['motion'][:,0,6].numpy()
    # Four classes of loaded motion. Use proximity-supported slow examples once
    # every four batches to avoid training the policy to dwell on the wall.
    masks={name:chosen[:,k] for name,k in [('pick',0),('carry',1),('rim',2),('return',4),
            ('replacement_pick',5),('placement',6),('closure',7)]}
    masks.update(wall=f[:,:4].any(1)&chosen[:,3],floor=f[:,4]&chosen[:,3],
                 active=surface&(speed>.08)&(slow<.5),slow=surface&(slow>=.5))
    pools={k:np.flatnonzero(v) for k,v in masks.items()}
    assert min(len(v) for v in pools.values())>=128
    counts={k:0 for k in pools}
    focus=np.empty((steps,12),dtype=np.int64)
    groups=['pick','carry','rim','rim','wall','floor','active','contrast',
            'return','replacement_pick','placement','closure']
    # The retention sample can also occur in a late cohort. Within each batch
    # each (episode,tick) must be unique across both halves.
    occupied=[set(x)for x in keep.tolist()]
    for j,name in enumerate(groups):
        for role in (['slow','carry'] if name=='contrast' else [name]):
            ticks=np.arange(steps)
            if name=='contrast':ticks=ticks[(ticks%4==0)==(role=='slow')]
            cand=pools[role]
            for i,k in zip(ticks,balanced(cand,len(ticks)),strict=True):
                for _ in range(32):
                    if k not in occupied[i]:break
                    k=rng.choice(cand)
                else:raise AssertionError('Cannot draw a unique training query')
                focus[i,j]=k;occupied[i].add(k)
            counts[role]+=len(ticks)
    assert all(len(v)==24 for v in occupied)
    order=np.random.default_rng(seed+860).random((steps,2,12)).argsort(-1)
    ix=np.take_along_axis(np.concatenate([keep,focus],1).reshape(steps,2,12),order,-1).reshape(steps,24)
    p=m['pairs'].numpy()
    def digest(v):return hashlib.sha256(p[v].astype('<i8').tobytes()).hexdigest()
    assert len(np.unique(p[focus,0]))==216 and len(np.unique(p[keep,0]))==802
    anchor=ix[:,::2]
    rec=dict(draw=digest(ix),keep_draw=digest(ix[:,:12]),focus_draw=digest(ix[:,12:]),
          late_examples=int(focus.size),late_episodes=216,cohort_counts=counts,
          pool_counts={k:len(v)for k,v in pools.items()},
          anchored_surface=int(surface[anchor].sum()),anchored_slow=int(masks['slow'][anchor].sum()),
          anchored_clearance=int(labels['clearance_mask'].numpy()[anchor].sum()))
    assert rec['anchored_surface']>500 and rec['anchored_slow']>64 and rec['anchored_clearance']>1000
    return torch.as_tensor(ix,device=device),rec

def compact(m,batches):
    # Never move unused 2048-wide token grids to the accelerator.
    assert batches.device.type=='cpu'
    used,remap=torch.unique(batches,sorted=True,return_inverse=True)
    assert (used[:12832]==torch.arange(12832)).all()
    layout=[];n=0
    for p,src,start in m['layout']:
        hits=used[(used>=start)&(used<start+len(src))]-start
        if len(hits):
            layout.append((p,src[hits],n))
            n+=len(hits)
    assert n==len(used)
    pairs=m['pairs'][used]
    assert torch.equal(pairs[remap],m['pairs'][batches])
    measured={r['episode'] for r in read(CLEAR/'index.json')['records']}
    return dict(layout=layout,n=n,pairs=pairs,labels={k:v[used] for k,v in m['labels'].items()},
                measured=sum(int(e) in measured for e in pairs[:,0].tolist())),remap


"""Development-only retrospective task segments for imitation diagnostics.

No actions are selected here. Markers are weak labels from demonstration
commands and measured joints and are never supplied to a policy.
"""
from hashlib import sha256
from pathlib import Path
import csv
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation

from generalist_codec import encode
from geometry import fk
from ground_data import mark,record

OUT=Path('out/recheck/generalist-demo/segments')
PHASES=('approach','part','sponge_pickup','wipe','replace','close')


def require(value,message):
    if not value:
        raise ValueError(message)


def dev_manifest():
    with Path('out/anchor-check/manifest.csv').open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['split']=='dev']
    require(len(rows)==49 and len({r['episode'] for r in rows})==len(rows),'Incomplete dev manifest')
    return sorted(rows,key=lambda r:int(r['episode']))


def source(row):
    ep=int(row['episode'])
    rec=record(ep)
    require(rec['split']==row['split']=='dev','Development episodes only')
    f=next((Path(rec['path'])/'data').rglob('*.parquet'))
    table=pq.read_table(f,columns=['action','observation.state'],use_threads=False)
    def vec(key,n):
        return table[key].combine_chunks().values.to_numpy().reshape(-1,n).astype('f',copy=True)
    a,q=vec('action',20),vec('observation.state',77)
    require(sha256(a.tobytes()).hexdigest()==row['action_hash'],'Action source mismatch')
    require(len(q)==len(a)==int(row['frames']),'Bad episode length')
    return a,q


def split(ep,a,q):
    n=len(q)
    # Retain the established peak proxy before the first sustained part close.
    _,peak,g,r=mark(a)
    pulses=[(int(i),int(j)) for i,j in np.flatnonzero(
        np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2)]
    candidates=[(s,e) for s,e in pulses if s>=r+32 and e-s>=60]
    require(bool(candidates),f'{ep}: no post-part sustained close')
    u,v=candidates[0]
    tip=fk(torch.from_numpy(q))[:,0].numpy()
    tip=tip[:,:,:3,3]-.21*tip[:,:,:3,0]
    # A measured lift is stronger evidence than the command alone. It still
    # does not prove that a particular object was grasped or touched a surface.
    idx=np.arange(u,min(v,u+240))
    raised=((tip[idx,1,2]-tip[u,1,2]>.10)&(q[idx,69]>.85)&(q[idx,69]<1.665))
    rises=np.flatnonzero(np.convolve(raised.astype(int),np.ones(4,dtype=int),mode='valid')==4)
    lift=int(idx[rises[0]]) if len(rises) else int(min(u+96,v-1))
    anchor=Path(f'out/recheck/intent-replace/cache/{ep:03d}.npz')
    if anchor.exists():
        with np.load(anchor) as z:
            require(bool(z['dev']) and int(z['ep'])==ep,'Replacement proxy split')
            i,j=int(z['close']),int(z['release'])
        require((i,j) in pulses,'Replacement marker not in source')
    else:
        # A conservative fallback, separately marked uncertain. It is only a
        # partition of held-out demonstration targets for offline reporting.
        late=[(s,e) for s,e in pulses if s>=v and e-s>=140 and e<=n-150]
        require(bool(late),f'{ep}: unresolved late label')
        i,j=late[-1]
    prior=[e for s,e in pulses if s>=u and e<=i and e-s>=60]
    require(bool(prior),'Missing sustained right-hand sequence before replacement')
    k=prior[-1]
    # Keep each release edge with the manipulation that prompted it.
    bounds=[0,int(peak)+1,int(r)+1,lift,k+1,j+1,n]
    require(np.all(np.diff(bounds)>0),f'{ep}: invalid segment ordering {bounds}')
    label=np.searchsorted(bounds[1:],np.arange(n),side='right').astype(np.int8)
    uncertain=np.zeros(n,bool)
    flags={s:[] for s in PHASES}
    def flag(stages,reason):
        for stage in stages:
            flags[stage].append(reason)
            uncertain[label==PHASES.index(stage)]=True
    for cut in bounds[1:-1]:
        uncertain[max(0,cut-12):cut+12]=True
    if not anchor.exists():flag(('wipe','replace','close'),'fallback terminal grip')
    if not len(rises):flag(('sponge_pickup','wipe'),'no measured loaded rise within 240 rows')
    if not (45<=u-r<=510 and 80<=r-g<=540):
        flag(('part','sponge_pickup'),'weak pickup outside legacy timing envelope')
    if not np.any((q[i:j,69]>.85)&(q[i:j,69]<1.665)&(tip[i:j,1,2]-tip[i,1,2]>.10)):
        flag(('replace',),'no measured loaded rise during terminal close')
    if np.ptp(tip[j:,0,2])<.08:
        flag(('close',),'weak terminal left-tip vertical range')
    if not np.any((tip[lift:v,1,2]<1.1)&(q[lift:v,69]>.85)&(q[lift:v,69]<1.665)):
        flag(('wipe',),'no low loaded wrist observation in first grip')
    # Regrips can belong to wiping, replacement or a recovery. Record the
    # broader interval separately from the first sustained wipe candidate.
    if k>v:uncertain[v+1:k+1]=True
    first_wipe=(np.arange(n)>=lift)&(np.arange(n)<=v)
    retry=np.zeros(n,bool)
    for (s,e),(next_s,_) in zip(pulses,pulses[1:]):
        if s>r and e-s<=60 and next_s-e<=150:
            retry[max(0,s-12):min(n,next_s+13)]=True
    meta=dict(episode=ep,frames=n,intervals={s:[int(bounds[k]),int(bounds[k+1])] for k,s in enumerate(PHASES)},
        first_grasp=int(g),first_release=int(r),sponge_candidate=u,first_sponge_release=v,
        loaded_rise_observed=bool(len(rises)),replacement_candidate=i,replacement_release=j,
        legacy_replacement=anchor.exists(),flags=flags)
    return meta,dict(phase=label,uncertain=uncertain,first_wipe=first_wipe,retry=retry)


def selection(a,ix,layout):
    if layout=='original':
        return ix
    if layout not in ('edges','extended'):
        raise ValueError('Unsupported cache layout')
    # Reconstruct the additional starts independently from recorded commands.
    # Supplementary files are optional. A missing or duplicate requested row
    # is rejected when the saved predictions are checked against this index.
    edge=np.flatnonzero(np.any(np.diff(a[:,14:16]<0,axis=0),axis=1))+1
    want=np.unique(np.r_[edge,edge-2,edge-edge%4])
    extra=np.setdiff1d(want,ix)
    require(len(extra) and extra.min()>=0 and extra.max()+16<=len(a),'Bad edge starts')
    return extra if layout=='edges' else np.union1d(ix,extra)


def build(layout='original'):
    cols=[]
    meta=[]
    for row in dev_manifest():
        ep=int(row['episode'])
        a,q=source(row)
        info,flags=split(ep,a,q)
        f=Path(f'out/joint-pilot/features/{ep:03d}.pt')
        cache=torch.load(f,mmap=True,weights_only=True,map_location='cpu')
        ix=cache['ix'].numpy().copy()
        require(np.all(np.diff(ix)>0) and ix[0]==0 and ix[-1]+16<=len(a),'Malformed cache indices')
        t=ix[:,None]+np.arange(16)
        require(np.array_equal(cache['raw'].numpy(),q[ix]),'Measured state mismatch')
        require(np.array_equal(cache['y'].numpy(),a[t]),'Target window mismatch')
        ix=selection(a,ix,layout)
        t=ix[:,None]+np.arange(16)
        codes=encode(torch.from_numpy(a)).numpy()
        measured=fk(torch.from_numpy(q[ix]))[:,0].numpy()
        orientation=Rotation.from_matrix(measured[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(-1,2,4)
        cols.append(dict(measured_xyz=measured[:,:,:3,3],measured_quat=orientation,jaw=q[ix][:,[65,69]],
                         episode=np.full(len(ix),ep,dtype='i8'),ix=ix,target=codes[t],
            prior=codes[np.maximum(ix-1,0)],**{name:v[t] for name,v in flags.items()}))
        meta.append(info)
    data={k:np.concatenate([item[k] for item in cols]) for k in cols[0]}
    return data,meta


if __name__=='__main__':
    torch.set_num_threads(1)
    data,rows=build()
    print('Dev rows',len(rows),len(data['ix']),'legacy anchors',sum(r['legacy_replacement'] for r in rows))
    for name in PHASES:
        print(name,sum(bool(r['flags'][name]) for r in rows),'weak',int((data['phase']==PHASES.index(name)).sum()))

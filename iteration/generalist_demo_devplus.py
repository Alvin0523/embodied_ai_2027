"""Development observations and matching for the GR00T forward-only audit.

Only three disjoint development sources are eligible. Canonical model input
order keeps original windows first and the two additions last. The report
reader independently validates each target against the source demonstration.
"""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import generalist_edges as edges
import generalist_approach as approach
from generalist_dense import J,D,cached,read,hash_index,sha,digest
from generalist_data import history,manifest
from generalist_demo_labels import OUT,require,source,split,selection,encode,fk
from generalist_demo_segments import validate,save

ROOT=OUT/'devplus'
COUNTS=(9798,1589,108)
TOTAL=sum(COUNTS)
INPUTS=('vl','att','image','state','context')
ADDITIONS=(edges,approach)


def blocks(*,complete,rehash=False):
    rows=[r for r in manifest() if r['split']=='dev']
    require(len(rows)==49 and len({r['action_hash'] for r in rows})==49,'Development manifest')
    groups=[]
    zero=set()
    for r in rows:
        ep=int(r['episode'])
        f=J/f'{ep:03}.pt'
        g=D/f'{ep:03}.pt'
        d=cached(g)
        idx=d['ix'].numpy()
        require(d['dev'].all() and (d['episode']==ep).all() and idx[0]==0,'Original split')
        if not d['context'][0,18:95].any():zero.add(ep)
        groups.append(dict(ep=ep,kind=0,ix=idx,features=f,labels=g,row=r,ready=True))
    require(len(zero)==4,'Expected four zero joint starts')
    for kind,mod in enumerate(ADDITIONS,1):
        _,records,stamp=mod.verify_plan('dev')
        expected={int(r['episode']) for r in rows} if kind==1 else zero
        require(set(records)==expected,'Supplement episode mismatch')
        for base in groups[:49]:
            ep=base['ep']
            if ep not in records:continue
            rec=records[ep]
            require(rec['split']=='dev' and rec['action_hash']==base['row']['action_hash'] and
                    rec['old_sha']==hash_index(base['ix']),'Unmatched supplemental source')
            f,g,marker=mod.paths(ep,'dev')
            ok=mod.done(rec,stamp,verify=rehash)
            require(ok or not complete,'Missing verified cache '+str(marker))
            idx=np.asarray(rec['indices'],dtype=np.int64)
            require(hash_index(idx)==rec['added_sha'],'Supplement start fingerprint')
            groups.append(dict(ep=ep,kind=kind,ix=idx,features=f,labels=g,row=base['row'],ready=ok))
    ep=np.concatenate([np.full(len(b['ix']),b['ep'],dtype=np.int64) for b in groups])
    ix=np.concatenate([b['ix'] for b in groups])
    kind=np.concatenate([np.full(len(b['ix']),b['kind'],dtype=np.int8) for b in groups])
    require(tuple(np.bincount(kind))==COUNTS and len(set(zip(ep,ix)))==TOTAL,'Coverage or duplicate query')
    require(all(np.all(np.diff(b['ix'])>0) and b['ix'][0]>=0 and b['ix'][-1]+16<=int(b['row']['frames'])
                for b in groups),'Invalid starts')
    for b in groups:
        if b['kind']!=0:continue
        union=ix[ep==b['ep']]
        if b['ep'] in zero:require(np.isin(np.arange(0,161,4),union).all(),'Approach grid')
    return groups,dict(episode=ep,ix=ix,kind=kind)


def checked(b):
    require(b['ready'],'Missing cache')
    v,m=cached(b['features']),cached(b['labels'])
    n=len(b['ix'])
    require(m['dev'].all() and (m['episode']==b['ep']).all() and torch.equal(v['episode'],m['episode'])
            and torch.equal(v['ix'],m['ix']) and np.array_equal(b['ix'],m['ix'].numpy()),'Cache rows')
    require(v['vl'].shape==(n,231,2048) and v['vl'].dtype==torch.bfloat16 and
            v['state'].shape==(n,132) and v['att'].shape==v['image'].shape==(n,231) and
            (v['image'].sum(1)==192).all() and m['context'].shape==(n,490) and
            m['target'].shape==(n,16,24),'Input dimensions')
    require(all(torch.isfinite(x).all() for x in (m['context'],m['target'],v['state'])),'Nonfinite cache')
    return v,m


def reference(groups,queries):
    """Read each raw episode once. Reconstruct labels even if extraction is pending."""
    query_order=np.lexsort((queries['ix'],queries['episode']))
    sorted_q={k:v[query_order] for k,v in queries.items()}
    cols=[]
    episodes=[]
    for ep in sorted(set(sorted_q['episode'].tolist())):
        items=[b for b in groups if b['ep']==ep]
        a,q=source(items[0]['row'])
        orig=items[0]['ix']
        additional=selection(a,orig,'edges')
        require(np.array_equal(items[1]['ix'],additional),'Supplement differs from raw gripper changes')
        starts=np.union1d(orig,additional)
        if not q[0].any():
            extra=np.setdiff1d(np.arange(4,161,4),starts)
            require(len(items)==3 and np.array_equal(items[2]['ix'],extra),'Approach rows')
            starts=np.union1d(starts,extra)
        else:require(len(items)==2,'Unexpected approach rows')
        require(np.array_equal(sorted_q['ix'][sorted_q['episode']==ep],starts),'Union mismatch')
        ac=torch.from_numpy(a)
        st=torch.from_numpy(q)
        code=encode(ac).numpy()
        for b in items:
            if not b['ready']:continue
            v,d=checked(b)
            idx=b['ix']
            u=idx[:,None]+np.arange(16)
            require(np.array_equal(v['raw'].numpy(),q[idx]) and np.array_equal(v['y'].numpy(),a[u]),
                    'Source q/action mismatch')
            require(np.allclose(d['target'].numpy(),code[u],atol=2.e-6,rtol=0),'Absolute target mismatch')
            require(torch.allclose(d['context'],history(st,ac,d['ix']),atol=2.e-6,rtol=0),'History mismatch')
        info,flags=split(ep,a,q)
        episodes.append(info)
        t=starts[:,None]+np.arange(16)
        measured=fk(st[starts])[:,0].numpy()
        rot=Rotation.from_matrix(measured[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(-1,2,4)
        cols.append(dict(target=code[t],prior=code[np.maximum(starts-1,0)],
            zero=np.full(len(starts),not q[0].any(),dtype=bool),
            measured_xyz=measured[:,:,:3,3],measured_quat=rot,jaw=q[starts][:,[65,69]],
            **{name:v[t] for name,v in flags.items()}))
    return dict(sorted_q,**{k:np.concatenate([item[k] for item in cols]) for k in cols[0]}),episodes


def reuse(spec,original):
    """Validate an existing dev-only prediction set from the identical checkpoint."""
    file=Path(spec['reuse'])
    require(file.name=='predictions.npz' and sha(file)==spec['reuse_sha256'],'Unverified original predictions')
    trial=file.parent
    base=trial.parent.parent
    receipt=read(base/'dispatch.json')
    require(receipt['script'] in ('night_generalist_dev','night_generalist_motion_dev') and
            receipt['plan_hash']==sha(base/'plan.json') and
            receipt['entry_hash']==sha(Path('iteration')/(receipt['script']+'.py')) and
            (base/'job.id').read_text().strip()==trial.parent.name,'Invalid original dispatch')
    old=read(base/'plan.json')[int(trial.name)]
    meta=read(trial/'summary.json')
    require(old['sha256']==spec['sha256'] and meta['study']=='dev' and old['name']==meta['name'] and
            meta['windows']==COUNTS[0] and meta['episodes']==49,'Checkpoint or cohort mismatch')
    for path,value in old['files'].items():
        require(sha(Path(path))==value,'Changed model dependency '+path)
    expected={k:original[k] for k in ('episode','ix','target')}
    order=np.lexsort((expected['ix'],expected['episode']))
    with np.load(file,allow_pickle=False) as z:
        raw={k:z[k] for k in ('episode','ix','target','code')}
    code=validate(raw,{k:v[order] for k,v in expected.items()})[np.argsort(order)]
    mm=1e3*np.linalg.norm(code[:,:4,3:6]-expected['target'][:,:4,3:6],axis=-1).mean()
    require(abs(mm-meta['right_mm'])<.002,'Reused prediction aggregate')
    return code


def signature(queries):
    return {k:hash_index(queries[k]) for k in ('episode','ix','kind')}


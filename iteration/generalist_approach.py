"""Additional RGB and GR00T features for original zero-joint demonstration starts.

Selection is offline only. Serving never receives an episode, clock, scene,
trajectory, phase or selection flag. Training and evaluation are separate.
"""
import fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

import generalist_dense as dense
import generalist_edges as edges
from generalist_dense import (J,D,CAMS,SHAPES,HORIZON,CHECKPOINT,GENERALIST,read,cached,atomic,sha,
    digest,hash_index,allowed,same,embed)
from zipfile import ZipFile

ROOT=Path('out/recheck/night-generalist-approach')
TRAIN=ROOT/'train'
EVAL=ROOT/'evaluation-only'
FEATURES=TRAIN/'features'
ALIGNED=TRAIN/'aligned-v1'
READY=TRAIN/'ready'
DEV_FEATURES=EVAL/'features'
DEV_ALIGNED=EVAL/'aligned-v1'
DEV_READY=EVAL/'ready'
PLAN=ROOT/'plan.json'
GRID=np.arange(4,161,4,dtype=np.int64)
SPLITS=('train','dev')

def read_first(path,key,n):
    with ZipFile(path) as z, z.open(key+'.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and dtype==np.dtype('uint8') and n<=shape[0]
        sub=(n,)+shape[1:]
        return np.frombuffer(f.read(int(np.prod(sub))),dtype=dtype).reshape(sub)

def area(split):
    assert split in SPLITS
    return TRAIN if split=='train' else EVAL
def paths(i,split):
    name=f'{i:03}'
    p=area(split)
    return p/'features'/(name+'.pt'),p/'aligned-v1'/(name+'.pt'),p/'ready'/(name+'.json')
def records(split):
    return {r['episode']:r for r in read(area(split)/'index.json')['episodes']}
def available(i,split='train'):return paths(i,split)[2].is_file()
def hashes(split):
    files=edges.hashes(split)
    for name in ('generalist_approach','night_generalist_approach'):
        path=Path('iteration')/(name+'.py')
        files[str(path)]=sha(path)
    path=area(split)/'index.json'
    files[str(path)]=sha(path)
    return files

def indices(r,oldix):
    """Exclude any start already held by the original, dense or event cache."""
    assert oldix[0]==0 and hash_index(oldix)==r['old_sha']
    starts=oldix.numpy()
    if r['split']=='train':
        dense_ix,_=dense.starts(starts,r['frames'])
        starts=np.union1d(starts,dense_ix)
    else:assert r['split']=='dev'
    starts=np.union1d(starts,r['indices'])
    missing=np.setdiff1d(GRID,starts)
    assert len(missing)>0 and missing[-1]+HORIZON<=r['frames']
    assert not np.isin(missing,starts).any() and np.isin(GRID,np.union1d(missing,starts)).all()
    return missing

def candidate(src):
    i=src['episode']
    split=src['split']
    old=cached(D/f'{i:03}.pt')
    assert old['ix'][0]==0 and (old['dev']==(split=='dev')).all() and (old['episode']==i).all()
    if old['context'][0,18:95].any():return None
    assert not old['context'][0,95:].any()
    ix=indices(src,old['ix'])
    rec={k:src[k] for k in ('episode','split','batch','action_hash','frames','old_sha')}
    rec.update(indices=ix.tolist(),new_windows=len(ix),added_sha=hash_index(ix))
    return rec

def prepare(rec):
    start=time.monotonic()
    split=rec['split']
    i=rec['episode']
    dev=split=='dev'
    path,a,q=edges.source(rec)
    assert not q[0].any()
    old=cached(J/f'{i:03}.pt')
    o=cached(D/f'{i:03}.pt')
    assert (o['dev']==dev).all() and (old['episode']==i).all() and (o['episode']==i).all()
    assert torch.equal(old['ix'],o['ix']) and hash_index(old['ix'])==rec['old_sha']
    assert torch.equal(old['raw'],q[old['ix']])
    assert torch.equal(old['y'],a[old['ix'][:,None]+torch.arange(HORIZON)])
    new=torch.tensor(rec['indices'],dtype=torch.long)
    assert hash_index(new)==rec['added_sha']
    def aligned(t):
        m=dense.labels(i,q,a,t)
        m['dev'].fill_(dev)
        return m
    ref=old['ix'][:2]
    assert ref[0]==0 and 0<int(ref[1])<=16
    checklabels=aligned(ref)
    for key,v in checklabels.items():same(v,o[key][:2])
    d=aligned(new)
    assert all(torch.isfinite(x).all() for x in d.values())
    inputs=dict(ix=new,episode=d['episode'],raw=q[new],y=a[new[:,None]+torch.arange(HORIZON)])
    times=torch.cat((ref,new)).sort().values
    assert len(times)==len(times.unique()) and int(times[-1])<=160
    use=torch.searchsorted(times,new)
    check=torch.searchsorted(times,ref)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs={k:pool.submit(dense.camera,path,k,shape,times.tolist(),rec['frames']) for k,shape in zip(CAMS,SHAPES)}
        decoded={k:f.result() for k,f in fs.items()}
    frames={k:x[0] for k,x in decoded.items()}
    intensity={}
    for k in CAMS:
        source=read_first(J.parent/'frames'/f'{i:03}.npz',k,2)
        assert np.array_equal(source,frames[k][check.numpy()])
        intensity[k]=[float(source[0].mean()),float(source[0].std()),float(source[1].mean()),float(source[1].std())]
    gold={k:old[k][:2] for k in ('state','image','att','vl')}
    audit=dict(episode=i,split=split,evaluation_only=dev,windows=len(new),
               max_pts_frames=max(x[1] for x in decoded.values()),cpu_seconds=time.monotonic()-start,
               witness_indices=ref.tolist(),rgb_witness_match=True,first_two_mean_sd=intensity)
    return frames,q[times],gold,check,use,d,inputs,audit

def schedule():
    assert not (ROOT/'job.id').exists() and not (ROOT/'dispatch.json').exists()
    plan=[];seen=set()
    for split in SPLITS:
        source=edges.records(split)
        assert len(source)==(802 if split=='train' else 49)
        rows=[]
        for i,r in source.items():
            assert r['split']==split and i not in seen
            seen.add(i)
            rec=candidate(r)
            if rec is not None:rows.append(rec)
        assert len(rows)==(131 if split=='train' else 4)
        total=sum(r['new_windows'] for r in rows)
        report=dict(split=split,episodes=rows,grid=GRID.tolist(),new_windows=total,
                    covered_after=len(rows)*len(GRID),vl_bytes=total*231*2048*2)
        atomic(area(split)/'index.json',report)
        files=hashes(split)
        groups=[rows[::2],rows[1::2]] if split=='train' else [rows]
        for k,group in enumerate(groups):
            plan.append(dict(name=f'approach-{split}-{k:02}',partition=len(plan),split=split,
                             evaluation_only=split=='dev',episodes=[r['episode'] for r in group],
                             new_windows=sum(r['new_windows'] for r in group),files=files))
        print('INDEX',split,len(rows),total,report['covered_after'],report['vl_bytes'],flush=True)
    assert len(seen)==851 and len(plan)==3
    atomic(PLAN,plan)
    print('PLAN',[(p['split'],len(p['episodes']),p['new_windows']) for p in plan],flush=True)

def verify_plan(split):
    plan=read(PLAN)
    assert [p['split'] for p in plan]==['train','train','dev']
    assert len(set(i for p in plan for i in p['episodes']))==135
    parts=[p for p in plan if p['split']==split]
    rs=records(split)
    assert len(rs)==(131 if split=='train' else 4)
    assert sorted(rs)==sorted(i for p in parts for i in p['episodes'])
    files=hashes(split)
    for p in parts:
        assert p['files']==files and p['evaluation_only']==(split=='dev')
        assert p['new_windows']==sum(rs[i]['new_windows'] for i in p['episodes'])
    orig=edges.records(split)
    assert all(r['split']==split and candidate(orig[i])==r for i,r in rs.items())
    return plan,rs,digest(json.dumps(files,sort_keys=True).encode())

def publish(v,d,audit,rec,stamp):
    split=rec['split']
    vf,af,marker=paths(rec['episode'],split)
    assert not marker.exists() and (d['dev']==(split=='dev')).all()
    assert audit['episode']==rec['episode'] and audit['split']==split
    assert hash_index(v['ix'])==hash_index(d['ix'])==rec['added_sha']
    files={}
    for f,obj in [(af,d),(vf,v)]:
        tmp=f.with_suffix('.partial')
        torch.save(obj,tmp)
        files[str(f)]=dict(size=tmp.stat().st_size,sha256=sha(tmp))
        tmp.replace(f)
    audit.update(files=files,source_hash=stamp,added_sha=rec['added_sha'],action_hash=rec['action_hash'])
    atomic(marker,audit)
def done(rec,stamp,verify=False):
    split=rec['split']
    vf,af,marker=paths(rec['episode'],split)
    if not marker.exists():return False
    info=read(marker)
    assert info['source_hash']==stamp and info['split']==split and info['evaluation_only']==(split=='dev')
    assert info['action_hash']==rec['action_hash'] and info['added_sha']==rec['added_sha']
    assert info['rgb_witness_match'] and min(info['all_tokens_cosine']+info['image_tokens_cosine'])>.98
    for path in (vf,af):
        obj=info['files'][str(path)]
        assert path.stat().st_size==obj['size']
        if verify:assert sha(path)==obj['sha256']
    v,d=cached(vf),cached(af)
    assert (d['episode']==rec['episode']).all() and (d['dev']==(split=='dev')).all()
    assert torch.equal(v['episode'],d['episode']) and torch.equal(v['ix'],d['ix'])
    assert hash_index(v['ix'])==rec['added_sha'] and v['vl'].shape==(rec['new_windows'],231,2048)
    return True

def worker():
    torch.set_num_threads(1)
    actual=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    spec=read(actual/'plan.json')[index]
    split=spec['split']
    plan,rs,stamp=verify_plan(split)
    assert spec==plan[spec['partition']]
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=6 and allowed(ROOT) and allowed(GENERALIST) and allowed(actual)
    assert Path(os.environ['ECM_CHECKPOINT']).resolve()==CHECKPOINT.resolve()
    job=os.environ['SLURM_ARRAY_JOB_ID']
    dest=actual/job/str(index)
    base=area(split)
    for path in (dest,base/'features',base/'aligned-v1',base/'ready',base/'locks'):
        path.mkdir(exist_ok=True,parents=True)
    with (base/'locks'/f"{spec['partition']:02}.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=[i for i in spec['episodes'] if not done(rs[i],stamp,verify=True)]
        print('PARTITION',spec['partition'],split,'pending',len(todo),'of',len(spec['episodes']),flush=True)
        start=time.monotonic()
        completed=0
        if todo:
            assert torch.cuda.is_available()
            from joint_features import Whole
            print('GPU',torch.cuda.get_device_name(),flush=True)
            with ThreadPoolExecutor(max_workers=1) as prefetch:
                fut=prefetch.submit(prepare,rs[todo[0]])
                model=Whole()
                for k,i in enumerate(todo):
                    assert allowed(ROOT) and allowed(GENERALIST) and allowed(actual)
                    bundle=fut.result()
                    if k+1<len(todo):fut=prefetch.submit(prepare,rs[todo[k+1]])
                    v,d,audit=embed(model,bundle)
                    audit.update(job=job,index=index,partition=spec['partition'])
                    publish(v,d,audit,rs[i],stamp)
                    assert done(rs[i],stamp)
                    del v,d,bundle
                    completed+=audit['windows']
                    elapsed=time.monotonic()-start
                    speed=completed/elapsed
                    left=sum(rs[j]['new_windows'] for j in todo[k+1:])
                    status=dict(split=split,completed=k+1,total=len(todo),windows=completed,latest=i,elapsed_s=elapsed,
                                windows_per_s=speed,remaining_estimate_s=left/speed,peak_gb=torch.cuda.max_memory_allocated()/1.e9,
                                cpu_s=audit['cpu_seconds'],gpu_s=audit['embed_seconds'],
                                min_witness_cos=min(audit['all_tokens_cosine']+audit['image_tokens_cosine']))
                    atomic(dest/'progress.json',status)
                    print('READY',status,flush=True)
        assert all(done(rs[i],stamp) for i in spec['episodes'])
        info=dict(partition=spec['partition'],split=split,evaluation_only=split=='dev',episodes=spec['episodes'],
                  windows=spec['new_windows'],resumed=len(spec['episodes'])-len(todo),verified=True,
                  elapsed_s=time.monotonic()-start)
        atomic(dest/'summary.json',info)
        print('PASS',info,flush=True)

def validate(complete=False):
    for split in SPLITS:
        _,rs,stamp=verify_plan(split)
        samples=[]
        for i,r in enumerate(rs.values()):
            if complete:
                assert done(r,stamp,verify=True),r['episode']
            else:
                bundle=prepare(r)
                samples.append(bundle[-1])
                if i%20==0:print('CPU',split,i+1,bundle[-1],flush=True)
                del bundle
        out=dict(split=split,episodes=len(rs),source_hash=stamp,actual_cache_verified=complete,examples=samples)
        atomic(area(split)/('complete.json' if complete else 'cpu-check.json'),out)
        print('PASS',split,len(rs),'actual_cache_verified',complete,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    assert __debug__
    if sys.argv[1:]==['--plan']:schedule()
    elif sys.argv[1:]==['--check']:validate()
    elif sys.argv[1:]==['--verify']:validate(complete=True)
    else:raise SystemExit('Choose --plan, --check or --verify. Extraction uses night_generalist_approach.py.')

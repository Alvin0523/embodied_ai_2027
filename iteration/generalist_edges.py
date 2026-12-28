"""Supplemental observations at demonstration gripper command changes.

Training and evaluation-only examples have separate source records, arrays,
locks, and artifact directories. No newly extracted frame is a policy input
other than the same RGB and measured state used by the whole-task cache.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl,json,os,sys,time
import av,numpy as np,torch,pyarrow.parquet as pq
import generalist_dense as dense
from generalist_dense import (J,D,CAMS,HORIZON,MEDIA_HZ,META,SHAPES,GENERALIST,CHECKPOINT,
    atomic,read,cached,sha,digest,hash_index,allowed,same,check_rgb,embed)

ROOT=Path('out/recheck/night-generalist-edges')
TRAIN=ROOT/'train'
EVAL=ROOT/'evaluation-only'
FEATURES=TRAIN/'features'
ALIGNED=TRAIN/'aligned-v1'
READY=TRAIN/'ready'
DEV_FEATURES=EVAL/'features'
DEV_ALIGNED=EVAL/'aligned-v1'
DEV_READY=EVAL/'ready'
PLAN=ROOT/'plan.json'
SHARDS=8
SPLITS=('train','dev')

def area(split):
    assert split in SPLITS
    return TRAIN if split=='train' else EVAL
def paths(i,split):
    slug=f'{i:03}'
    p=area(split)
    return p/'features'/(slug+'.pt'),p/'aligned-v1'/(slug+'.pt'),p/'ready'/(slug+'.json')
def available(i,split='train'):
    return paths(i,split)[2].is_file()
def records(split):
    return {r['episode']:r for r in read(area(split)/'index.json')['episodes']}
def hashes(split):
    files=dense.source_files()
    for p in [dense.COVERAGE,Path('iteration/generalist_edges.py'),Path('iteration/night_generalist_edges.py'),area(split)/'index.json']:
        files[str(p)]=sha(p)
    return files

def source(rec):
    split=rec['split']
    i=rec['episode']
    if split=='train':return dense.source(rec)
    assert split=='dev'
    r=read(META/f'{i:03}.json')
    assert r['split']=='dev' and r['fps']==MEDIA_HZ and r['frames']==rec['frames']
    path=Path(r['path'])
    f,=(path/'data').rglob('*.parquet')
    t=pq.read_table(f,columns=['observation.state','action','timestamp','frame_index'],use_threads=False,pre_buffer=False)
    def matrix(key,width):
        x=t.column(key).combine_chunks().values.to_numpy().reshape(len(t),width).astype('f',copy=True)
        assert np.isfinite(x).all()
        return torch.from_numpy(x)
    a=matrix('action',20);q=matrix('observation.state',77)
    assert len(a)==int(r['frames']) and digest(a.numpy().tobytes())==rec['action_hash']
    idx=t.column('frame_index').to_numpy()
    assert np.array_equal(idx,np.arange(len(a)))
    assert np.abs(t.column('timestamp').to_numpy()*MEDIA_HZ-idx).max()<.1
    return path,a,q

def event_indices(a):
    closed=a[:,14:16].numpy()<0
    diff=np.diff(closed,axis=0)
    return [np.flatnonzero(diff[:,j])+1 for j in (0,1)]
def extra(a,old,split):
    events=event_indices(a)
    edge=np.unique(np.concatenate(events))
    assert len(edge)>0
    n=len(a)
    existing=np.asarray(old,dtype=np.int64)
    if split=='train':
        fill,_=dense.starts(existing,n)
        existing=np.union1d(existing,fill)
    else:assert split=='dev'
    # An episode starting at tick 0 and replanning every 4 commands issues
    # the transition at offset (t mod 4) of a chunk starting at t - (t mod 4).
    grid=edge-edge%4
    need=np.unique(np.concatenate([edge,edge-2,grid]))
    assert need[0]>=0 and need[-1]+HORIZON<=n
    add=np.setdiff1d(need,existing)
    assert len(add)>0
    union=np.union1d(add,existing)
    assert np.isin(need,union).all()
    assert len(union)==len(add)+len(existing)
    count=[]
    for t in events:
        prefix=np.searchsorted(existing,t,'right')-np.searchsorted(existing,t-4,'right')
        count.append(dict(events=len(t),previously_in_prefix=int(np.count_nonzero(prefix)),
                         originally_on_grid=int(np.isin(t-t%4,existing).sum()),
                         after_in_prefix=len(t),after_on_grid=len(t)))
    return add,events,count

def row_record(row):
    rec=dict(split=row['split'],episode=int(row['episode']),batch=row['batch'],
             action_hash=row['action_hash'],frames=int(row['frames']))
    _,a,q=source(rec)
    i=rec['episode']
    v=cached(J/f'{i:03}.pt');o=cached(D/f'{i:03}.pt')
    assert torch.equal(v['ix'],o['ix']) and (o['dev']==(rec['split']=='dev')).all()
    assert (v['episode']==i).all() and (o['episode']==i).all()
    assert torch.equal(v['raw'],q[o['ix']])
    assert torch.equal(v['y'],a[o['ix'][:,None]+torch.arange(HORIZON)])
    add,events,count=extra(a,o['ix'],rec['split'])
    rec.update(old_sha=hash_index(o['ix']),added_sha=hash_index(add),new_windows=len(add),
               indices=add.tolist(),left=events[0].tolist(),right=events[1].tolist(),counts=count)
    return rec

def schedule():
    import csv
    assert not (ROOT/'job.id').exists() and not (ROOT/'dispatch.json').exists()
    with dense.SOURCE.open() as f:
        rows=[r for r in csv.DictReader(f) if r['split'] in SPLITS]
    assert len(rows)==len(set(r['episode'] for r in rows))==len(set(r['action_hash'] for r in rows))==851
    plan=[]
    for split in SPLITS:
        sample=[r for r in rows if r['split']==split]
        assert len(sample)==(802 if split=='train' else 49)
        data=[]
        for j,r in enumerate(sample):
            data.append(row_record(r))
            if j%100==0:print('Index',split,j+1,flush=True)
        totals={side:{k:sum(r['counts'][j][k] for r in data) for k in data[0]['counts'][j]}
                for j,side in enumerate(('left','right'))}
        n=sum(x['new_windows'] for x in data)
        totals.update(windows=n,vl_bytes=n*231*2048*2)
        atomic(area(split)/'index.json',dict(split=split,episodes=data,totals=totals))
        files=hashes(split)
        buckets=[[] for _ in range(SHARDS if split=='train' else 1)]
        work=[0]*len(buckets)
        # Sparse rereads cost approximately video duration plus extracting each selected frame.
        def cost(r):return r['frames']+50*r['new_windows']
        for r in sorted(data,key=lambda x:(-cost(x),x['episode'])):
            k=work.index(min(work))
            work[k]+=cost(r)
            buckets[k].append(r)
        for k,items in enumerate(buckets):
            plan.append(dict(name=f'edges-{split}-{k:02d}',partition=len(plan),split=split,
                             evaluation_only=split=='dev',episodes=[r['episode'] for r in items],
                             new_windows=sum(r['new_windows'] for r in items),files=files))
        print('INDEX',split,totals,flush=True)
    assert len(plan)==SHARDS+1 and plan[-1]['split']=='dev'
    assert sorted(i for p in plan for i in p['episodes'])==sorted(int(r['episode']) for r in rows)
    atomic(PLAN,plan)
    print('PLAN',[(p['split'],len(p['episodes']),p['new_windows']) for p in plan],flush=True)

def camera(path,key,shape,idx,n):
    """Select exact PTS, seeking across long gaps but retaining nearby frames."""
    video,=(path/'videos'/('observation.images.'+key)).rglob('*.mp4')
    out=np.empty((len(idx),)+shape,dtype=np.uint8)
    with av.open(str(video)) as src:
        st=src.streams.video[0]
        st.thread_count=1
        assert int(st.frames)==n and abs(float(st.average_rate)-MEDIA_HZ)<.01 and st.start_time in (0,None)
        per=1/(MEDIA_HZ*st.time_base)
        last=-1
        decoder=src.decode(video=0)
        err=0.
        short_gop=False
        for j,target in enumerate(idx):
            if target-last>(18 if short_gop else 220):
                src.seek(int(target*per),stream=st,backward=True,any_frame=False)
                decoder=src.decode(video=0)
            for f in decoder:
                number=float(f.pts*st.time_base)*MEDIA_HZ
                tick=round(number)
                if tick==2 and f.key_frame:short_gop=True
                if tick<target:continue
                assert tick==target and abs(number-target)<.1
                err=max(err,abs(number-target))
                rgb=f.to_ndarray(format='rgb24')
                assert rgb.shape==shape
                out[j]=rgb
                last=target
                break
            else:raise ValueError(f'Missing frame {key} {target}')
    return out,err

def prepare(rec):
    start=time.monotonic()
    split=rec['split']
    i=rec['episode']
    path,a,q=source(rec)
    old=cached(J/f'{i:03}.pt')
    o=cached(D/f'{i:03}.pt')
    oldix=o['ix']
    dev=split=='dev'
    assert (o['dev']==dev).all() and (o['episode']==i).all()
    assert hash_index(oldix)==rec['old_sha'] and torch.equal(oldix,old['ix'])
    add,events,counts=extra(a,oldix,split)
    assert add.tolist()==rec['indices'] and hash_index(add)==rec['added_sha']
    assert events[0].tolist()==rec['left'] and events[1].tolist()==rec['right'] and counts==rec['counts']
    t=torch.from_numpy(add)
    def aligned(ix):
        d=dense.labels(i,q,a,ix)
        d['dev'].fill_(dev)
        return d
    for k,x in aligned(oldix).items():same(x,o[k])
    d=aligned(t)
    assert d['edge'].all() and all(torch.isfinite(x).all() for x in d.values())
    inputs=dict(ix=t,episode=d['episode'],raw=q[t],y=a[t[:,None]+torch.arange(HORIZON)])
    witness=torch.tensor([0,len(oldix)//2])
    ref=oldix[witness]
    times=torch.cat((t,ref)).sort().values
    assert times.unique().numel()==len(times)
    use=torch.searchsorted(times,t)
    check=torch.searchsorted(times,ref)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs={k:pool.submit(camera,path,k,shape,times.tolist(),rec['frames']) for k,shape in zip(CAMS,SHAPES)}
        results={k:f.result() for k,f in fs.items()}
    frames={k:r[0] for k,r in results.items()}
    gold={k:old[k][witness] for k in ('state','image','att','vl')}
    audit=dict(episode=i,split=split,evaluation_only=dev,windows=len(add),
               max_pts_frames=max(x[1] for x in results.values()),cpu_seconds=time.monotonic()-start,
               witness_indices=ref.tolist())
    return frames,q[times],gold,check,use,d,inputs,audit

def check_camera(rec,bundle):
    check_rgb(bundle[0],bundle[3],bundle[-1])
    meta=read(META/f"{rec['episode']:03}.json")
    assert meta['split']==rec['split']
    path=Path(meta['path'])
    ix=sorted(rec['indices']+bundle[-1]['witness_indices'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs={k:pool.submit(dense.camera,path,k,shape,ix,rec['frames']) for k,shape in zip(CAMS,SHAPES)}
        for k,f in fs.items():
            reference,err=f.result()
            assert np.array_equal(reference,bundle[0][k]) and err<.1
    bundle[-1]['sparse_equals_sequential']=True

def publish(v,d,audit,rec,stamp):
    split=rec['split']
    vf,af,marker=paths(rec['episode'],split)
    assert not marker.exists() and (d['dev']==(split=='dev')).all()
    assert audit['split']==split and audit['episode']==rec['episode']
    assert hash_index(v['ix'])==hash_index(d['ix'])==rec['added_sha']
    files={}
    for path,obj in [(af,d),(vf,v)]:
        tmp=path.with_suffix('.partial')
        torch.save(obj,tmp)
        files[str(path)]=dict(size=tmp.stat().st_size,sha256=sha(tmp))
        tmp.replace(path)
    audit.update(files=files,source_hash=stamp,added_sha=rec['added_sha'],action_hash=rec['action_hash'])
    atomic(marker,audit)

def done(rec,stamp,verify=False):
    split=rec['split']
    vf,af,marker=paths(rec['episode'],split)
    if not marker.exists():return False
    meta=read(marker)
    assert meta['source_hash']==stamp and meta['split']==split and meta['evaluation_only']==(split=='dev')
    assert meta['action_hash']==rec['action_hash'] and meta['added_sha']==rec['added_sha']
    assert min(meta['all_tokens_cosine']+meta['image_tokens_cosine'])>.98
    for f in (vf,af):
        item=meta['files'][str(f)]
        assert f.stat().st_size==item['size']
        if verify:assert sha(f)==item['sha256']
    d=cached(af);v=cached(vf)
    assert (d['episode']==rec['episode']).all() and (d['dev']==(split=='dev')).all()
    assert torch.equal(d['episode'],v['episode']) and torch.equal(d['ix'],v['ix'])
    assert hash_index(d['ix'])==rec['added_sha']
    assert v['vl'].shape==(rec['new_windows'],231,2048)
    return True

def verify_plan(split):
    plan=read(PLAN)
    assert len(plan)==SHARDS+1 and split in SPLITS
    assert all(v['split']==('dev' if k==SHARDS else 'train') and v['partition']==k for k,v in enumerate(plan))
    assert len(set(i for v in plan for i in v['episodes']))==851
    parts=[p for p in plan if p['split']==split]
    rs=records(split)
    assert sorted(rs)==sorted(i for p in parts for i in p['episodes'])
    assert len(rs)==(802 if split=='train' else 49)
    files=hashes(split)
    for p in parts:
        assert p['files']==files and p['evaluation_only']==(split=='dev')
        assert p['new_windows']==sum(rs[i]['new_windows'] for i in p['episodes'])
    assert all(r['split']==split for r in rs.values())
    return plan,rs,digest(json.dumps(files,sort_keys=True).encode())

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
                    if k==0:check_rgb(bundle[0],bundle[3],bundle[-1])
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
        checks=[]
        if complete:
            for r in rs.values():
                assert done(r,stamp,verify=True),r['episode']
        else:
            for batch in ('1','2','3','4'):
                rec=next(r for r in rs.values() if r['batch']==batch)
                bundle=prepare(rec)
                check_camera(rec,bundle)
                checks.append(bundle[-1])
                print('CPU',bundle[-1],flush=True)
                del bundle
        out=dict(split=split,episodes=len(rs),source_hash=stamp,actual_cache_verified=complete,examples=checks)
        atomic(area(split)/('complete.json' if complete else 'cpu-check.json'),out)
        print('PASS',split,len(rs),'actual_cache_verified',complete,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    assert __debug__
    if sys.argv[1:]==['--plan']:schedule()
    elif sys.argv[1:]==['--check']:validate()
    elif sys.argv[1:]==['--verify']:validate(complete=True)
    else:raise SystemExit('Choose --plan, --check or --verify. Extraction uses night_generalist_edges.py.')

"""Training-only GR00T cache extension for uncovered 16-command segments.

The unchanged original cache J, D and this module's FEATURES, ALIGNED have
disjoint starts. File names share the three-digit original episode ID.
An episode is published by writing READY last. Indices are bookkeeping only.
The inputs to Whole.build remain three public RGB views and measured joints.
"""
import csv, fcntl, hashlib, json, math, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import av
import numpy as np
import pyarrow.parquet as pq
import torch
from generalist_codec import HORIZON, MEDIA_HZ, encode
from generalist_data import J, D, ROOT as GENERALIST, history, forecast
from ground_data import CAMS
from night_start import allowed

ROOT=Path('out/recheck/night-generalist-dense')
FEATURES=ROOT/'features'
ALIGNED=ROOT/'aligned-v1'
READY=ROOT/'ready'
PLAN=ROOT/'plan.json'
COVERAGE=ROOT/'coverage.json'
SOURCE=Path('out/anchor-check/manifest.csv')
META=Path('out/galbot-live/validated')
CHECKPOINT=Path('pilot/batch-1798098725/checkpoints/001000/pretrained_model')
PARTITIONS=16
BATCH=8
SHAPES=((480,640,3),(224,224,3),(224,224,3))

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def read(path):return json.loads(path.read_text())
def cached(path):return torch.load(path,mmap=True,weights_only=True,map_location='cpu')
def digest(data):return hashlib.sha256(data).hexdigest()
def hash_index(ix):return digest(np.asarray(ix,dtype='<i8').tobytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def source_files():
    files=[SOURCE,Path('eval_galbot.py'),Path('train_galbot.py'),Path('pilot/batch1_16/meta/tasks.parquet'),
           CHECKPOINT/'config.json',CHECKPOINT/'policy_preprocessor.json',*CHECKPOINT.glob('policy_preprocessor*.safetensors')]
    files += [Path('iteration')/name for name in (
        'generalist_dense.py','night_generalist_dense.py','generalist_data.py','generalist_codec.py',
        'ground_data.py','ground_native.py','joint_features.py','joint_data.py','geometry.py','kinematics.json')]
    return {str(p):sha(p) for p in files}
def train():
    with SOURCE.open() as f:
        rows={int(r['episode']):r for r in csv.DictReader(f) if r['split']=='train'}
    assert len(rows)==len(set(r['action_hash'] for r in rows.values()))==802
    return rows
def original(row):
    assert row['split']=='train'
    i=int(row['episode'])
    d=cached(D/f'{i:03}.pt')
    assert not d['dev'].any() and (d['episode']==i).all()
    return d
def starts(ix,n):
    """Minimal greedy interval cover. Adjacent gaps have >=16 covered rows between."""
    h=HORIZON
    old=np.asarray(ix,np.int64)
    assert len(old) and old[0]==0 and np.all(np.diff(old)>0) and old[-1]+h<=n
    mask=np.zeros(n,dtype=bool)
    mask[old[:,None]+np.arange(h)]=True
    before=int(mask.sum())
    gaps=np.flatnonzero(np.diff(np.r_[False,~mask,False])).reshape(-1,2)
    added=np.asarray([min(int(t),n-h) for a,b in gaps for t in range(a,b,h)],dtype=np.int64)
    assert len(added)==sum((b-a+h-1)//h for a,b in gaps)
    assert not np.intersect1d(old,added).size and np.all(np.diff(added)>0)
    mask[added[:,None]+np.arange(h)]=True
    assert mask.all() and np.union1d(old,added)[-1]==n-h
    return added,before
def record(row,o):
    i=int(row['episode'])
    ix=o['ix'].numpy()
    n=int(row['frames'])
    new,count=starts(ix,n)
    assert len(new)>0
    info=dict(episode=i,batch=row['batch'],split='train',action_hash=row['action_hash'],frames=n,
              old_windows=len(ix),covered_before=count,new_windows=len(new),covered_after=n,
              old_sha=hash_index(ix),added_sha=hash_index(new),tail=int(new[-1]))
    return info,new
def schedule():
    assert not (ROOT/'job.id').exists() and not (ROOT/'dispatch.json').exists()
    rows=train()
    items=[]
    for r in rows.values():
        o=original(r)
        rec,new=record(r,o)
        v=cached(J/f"{rec['episode']:03}.pt")
        assert torch.equal(v['ix'],o['ix']) and torch.equal(v['episode'],o['episode'])
        items.append(rec)
    buckets=[[] for _ in range(PARTITIONS)]
    counts=[0]*PARTITIONS
    for rec in sorted(items,key=lambda v:(-v['new_windows'],v['episode'])):
        k=counts.index(min(counts))
        buckets[k].append(rec['episode'])
        counts[k]+=rec['new_windows']
    assert sorted(x for b in buckets for x in b)==sorted(rows)
    totals={k:sum(x[k] for x in items) for k in ('frames','covered_before','covered_after','new_windows','old_windows')}
    assert totals['frames']==totals['covered_after']==4064520
    assert totals['old_windows']==165913 and totals['new_windows']==sum(counts)==171431
    assert totals['covered_before']==1712709
    totals['windows_after']=sum(counts)+totals['old_windows']
    totals['new_vl_bytes']=sum(counts)*231*2048*2
    report=dict(totals=totals,episodes=items,partitions=buckets,counts=counts)
    atomic(COVERAGE,report)
    files=source_files()
    files[str(COVERAGE)]=sha(COVERAGE)
    plan=[dict(name=f'dense-train-{k:02d}',partition=k,episodes=ids,new_windows=counts[k],
               batch_size=BATCH,files=files) for k,ids in enumerate(buckets)]
    atomic(PLAN,plan)
    print('PLAN',totals,counts,flush=True)
    return plan

def source(row):
    i=int(row['episode'])
    assert row['split']=='train'
    r=read(META/f'{i:03}.json')
    assert r['split']=='train' and r['fps']==MEDIA_HZ and int(r['frames'])==int(row['frames'])
    path=Path(r['path'])
    f,=(path/'data').rglob('*.parquet')
    t=pq.read_table(f,columns=['observation.state','action','timestamp','frame_index'],use_threads=False,pre_buffer=False)
    def matrix(key,dims):
        x=t.column(key).combine_chunks().values.to_numpy().reshape(len(t),dims).astype('f',copy=True)
        assert np.isfinite(x).all()
        return torch.from_numpy(x)
    a=matrix('action',20);q=matrix('observation.state',77)
    assert len(a)==int(r['frames']) and digest(a.numpy().tobytes())==row['action_hash']
    idx=t.column('frame_index').to_numpy()
    assert np.array_equal(idx,np.arange(len(a)))
    assert np.abs(t.column('timestamp').to_numpy()*MEDIA_HZ-idx).max()<.1
    return path,a,q

def labels(i,q,a,t):
    h=history(q,a,t)
    y=a[t[:,None]+torch.arange(HORIZON)]
    f,v=forecast(q,a,t)
    s=torch.where((a[1:,14:16].sign()!=a[:-1,14:16].sign()).any(1))[0]+1
    edge=((t[:,None]-s[None,:]).abs()<=16).any(1)
    return dict(ix=t,episode=torch.full_like(t,i),dev=torch.zeros_like(t,dtype=torch.bool),context=h,
                target=encode(y),future=f,valid=v,edge=edge)
def same(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype
    assert torch.equal(x,y) or (x.is_floating_point() and torch.allclose(x,y,atol=1.e-6,rtol=0))
def base(row,rec):
    i=int(row['episode'])
    o=original(row)
    current,new=record(row,o)
    assert current==rec
    v=cached(J/f'{i:03}.pt')
    path,a,q=source(row)
    t=o['ix']
    assert torch.equal(v['ix'],t) and torch.equal(q[t],v['raw'])
    assert torch.equal(v['y'],a[t[:,None]+torch.arange(HORIZON)])
    # Recompute the old targets to catch any change to the alignment or context.
    for k,value in labels(i,q,a,t).items():same(value,o[k])
    u=torch.from_numpy(new)
    d=labels(i,q,a,u)
    assert all(torch.isfinite(x).all() for x in d.values())
    inputs=dict(ix=u,episode=d['episode'],raw=q[u],y=a[u[:,None]+torch.arange(HORIZON)])
    return path,v,d,inputs

def camera(path,key,shape,idx,n):
    video,=(path/'videos'/('observation.images.'+key)).rglob('*.mp4')
    frames=np.empty((len(idx),)+shape,dtype=np.uint8)
    pos=0
    max_pts=0.
    with av.open(str(video)) as src:
        st=src.streams.video[0]
        st.thread_count=1
        assert int(st.frames)==n and abs(float(st.average_rate)-MEDIA_HZ)<.01
        for t,frame in enumerate(src.decode(video=0)):
            if t!=idx[pos]:continue
            err=abs(float(frame.pts*st.time_base)*MEDIA_HZ-t)
            assert err<.1
            max_pts=max(max_pts,err)
            rgb=frame.to_ndarray(format='rgb24')
            assert rgb.shape==shape and rgb.dtype==np.uint8
            frames[pos]=rgb
            pos+=1
            if pos==len(idx):break
    assert pos==len(idx)
    return frames,max_pts

def prepare(row,rec):
    then=time.monotonic()
    path,v,d,inputs=base(row,rec)
    witnesses=torch.tensor([0,len(v['ix'])//2])
    refs=v['ix'][witnesses]
    times=torch.cat((inputs['ix'],refs)).sort().values
    assert times.unique().numel()==len(times)
    use=torch.searchsorted(times,inputs['ix'])
    check=torch.searchsorted(times,refs)
    raw=torch.empty(len(times),77)
    raw[use]=inputs['raw']
    raw[check]=v['raw'][witnesses]
    ix=times.tolist()
    with ThreadPoolExecutor(max_workers=3) as pool:
        work={k:pool.submit(camera,path,k,shape,ix,rec['frames']) for k,shape in zip(CAMS,SHAPES)}
        results={k:f.result() for k,f in work.items()}
    frames={k:m[0] for k,m in results.items()}
    audit=dict(episode=rec['episode'],windows=len(use),max_pts_frames=max(m[1] for m in results.values()),
               witness_indices=refs.tolist(),cpu_seconds=time.monotonic()-then)
    gold={k:v[k][witnesses] for k in ('state','image','att','vl')}
    return frames,raw,gold,check,use,d,inputs,audit

def check_rgb(frames,check,audit):
    i=audit['episode']
    old=cached(J/f'{i:03}.pt')
    oldrows=torch.searchsorted(old['ix'],torch.tensor(audit['witness_indices']))
    with np.load(J.parent/'frames'/f'{i:03}.npz') as z:
        assert np.array_equal(z['ix'],old['ix'].numpy())
        for k in CAMS:
            assert np.array_equal(z[k][oldrows.numpy()],frames[k][check.numpy()])
    audit['raw_witnesses_equal']=True

@torch.no_grad()
def embed(model,bundle):
    frames,raw,gold,check,use,d,v,audit=bundle
    start=time.monotonic()
    pieces=[]
    for j in range(0,len(raw),BATCH):
        data=model.build({k:x[j:j+BATCH] for k,x in frames.items()},raw[j:j+BATCH])
        assert set(data)==set(gold)
        pieces.append({k:x.detach().cpu() for k,x in data.items()})
    for k in gold:
        full=torch.cat([p[k] for p in pieces])
        assert full.shape==(len(raw),*gold[k].shape[1:]) and full.dtype==gold[k].dtype
        witness=full[check]
        if k=='vl':
            assert full.shape[1:]==(231,2048) and full.dtype==torch.bfloat16
            for name,sample in [('all_tokens',torch.ones_like(gold['image'])),('image_tokens',gold['image'])]:
                a=gold[k][sample].reshape(len(check),-1).float()
                b=witness[sample].reshape(len(check),-1).float()
                similarity=torch.nn.functional.cosine_similarity(a,b,dim=1)
                assert float(similarity.min())>.98,(audit['episode'],name,similarity)
                audit[name+'_cosine']=similarity.tolist()
        else:same(witness,gold[k])
        v[k]=full[use]
    assert v['state'].shape==(len(use),132) and (v['image'].sum(1)==192).all()
    assert torch.equal(v['ix'],d['ix']) and torch.equal(v['episode'],d['episode'])
    assert all(torch.isfinite(x).all() for x in v.values())
    audit['embed_seconds']=time.monotonic()-start
    return v,d,audit

def filepaths(i):
    return FEATURES/f'{i:03}.pt',ALIGNED/f'{i:03}.pt',READY/f'{i:03}.json'
def publish(v,d,audit,rec,source_hash):
    start=time.monotonic()
    paths=filepaths(rec['episode'])
    assert not paths[-1].exists()
    files={}
    for path,obj in [(paths[1],d),(paths[0],v)]:
        tmp=path.with_suffix('.partial')
        torch.save(obj,tmp)
        files[str(path)]=dict(size=tmp.stat().st_size,sha256=sha(tmp))
        tmp.replace(path)
    audit.update(write_seconds=time.monotonic()-start,files=files,input_hash=source_hash,
                 added_sha=rec['added_sha'],action_hash=rec['action_hash'])
    atomic(paths[-1],audit)
    return audit

def done(rec,source_hash,*,verify=False):
    vf,af,stamp=filepaths(rec['episode'])
    if not stamp.is_file():return False
    info=read(stamp)
    assert info['action_hash']==rec['action_hash'] and info['added_sha']==rec['added_sha']
    assert info['windows']==rec['new_windows'] and info['input_hash']==source_hash
    for path in (vf,af):
        item=info['files'][str(path)]
        assert item['size']==path.stat().st_size
        if verify:assert item['sha256']==sha(path)
    v,d=cached(vf),cached(af)
    assert not d['dev'].any() and (v['episode']==rec['episode']).all()
    assert torch.equal(v['episode'],d['episode']) and torch.equal(v['ix'],d['ix'])
    assert hash_index(d['ix'])==rec['added_sha']
    assert v['vl'].shape==(rec['new_windows'],231,2048) and v['vl'].dtype==torch.bfloat16
    assert min(info['all_tokens_cosine']+info['image_tokens_cosine'])>.98
    return True

def load_plan():
    plan=read(PLAN)
    assert len(plan)==PARTITIONS
    files=source_files()
    files[str(COVERAGE)]=sha(COVERAGE)
    assert all(p['files']==files for p in plan)
    source_hash=digest(json.dumps(files,sort_keys=True).encode())
    report=read(COVERAGE)
    rows=train()
    rec={r['episode']:r for r in report['episodes']}
    assert sorted(rec)==sorted(rows)==sorted(i for p in plan for i in p['episodes'])
    for k,p in enumerate(plan):
        assert p['partition']==k and p['episodes']==report['partitions'][k] and p['batch_size']==BATCH
        assert p['new_windows']==sum(rec[i]['new_windows'] for i in p['episodes'])
    return plan,rows,rec,source_hash

def worker():
    torch.set_num_threads(1)
    actual=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    plan,rows,records,identity=load_plan()
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    spec=read(actual/'plan.json')[index]
    assert spec==plan[spec['partition']]
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    assert Path(os.environ['ECM_CHECKPOINT']).resolve()==CHECKPOINT.resolve()
    assert allowed(ROOT) and allowed(GENERALIST) and allowed(actual)
    job=os.environ['SLURM_ARRAY_JOB_ID']
    dest=actual/job/str(index)
    for p in (dest,FEATURES,ALIGNED,READY,ROOT/'locks'):p.mkdir(parents=True,exist_ok=True)
    with (ROOT/'locks'/f"{spec['partition']:02}.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=[i for i in spec['episodes'] if not done(records[i],identity,verify=True)]
        print('partition',spec['partition'],'pending',len(todo),'windows',
              sum(records[i]['new_windows'] for i in todo),flush=True)
        begin=time.monotonic()
        progress=[]
        if todo:
            assert torch.cuda.is_available()
            from joint_features import Whole
            print('GPU',torch.cuda.get_device_name(),flush=True)
            with ThreadPoolExecutor(max_workers=1) as prefetch:
                fut=prefetch.submit(prepare,rows[todo[0]],records[todo[0]])
                model=Whole()
                for k,i in enumerate(todo):
                    assert allowed(ROOT) and allowed(GENERALIST) and allowed(actual)
                    bundle=fut.result()
                    if k+1<len(todo):
                        nxt=todo[k+1]
                        fut=prefetch.submit(prepare,rows[nxt],records[nxt])
                    if k==0:check_rgb(bundle[0],bundle[3],bundle[-1])
                    v,d,audit=embed(model,bundle)
                    assert audit['episode']==i and audit['windows']==records[i]['new_windows']
                    audit.update(job=job,index=index,partition=spec['partition'])
                    publish(v,d,audit,records[i],identity)
                    assert done(records[i],identity)
                    del bundle,v,d
                    progress.append(audit)
                    elapsed=time.monotonic()-begin
                    speed=sum(x['windows'] for x in progress)/elapsed
                    left=sum(records[n]['new_windows'] for n in todo[k+1:])
                    report=dict(completed=len(progress),total=len(todo),latest=i,windows_per_s=speed,
                                remaining_estimate_s=left/speed,elapsed_s=elapsed,
                                peak_gb=torch.cuda.max_memory_allocated()/1.e9,
                                min_witness_cos=min(audit['all_tokens_cosine']+audit['image_tokens_cosine']),
                                cpu_s=audit['cpu_seconds'],embed_s=audit['embed_seconds'])
                    atomic(dest/'progress.json',report)
                    print('READY',report,flush=True)
        assert all(done(records[i],identity) for i in spec['episodes'])
        info=dict(partition=spec['partition'],episodes=spec['episodes'],windows=spec['new_windows'],
                  resumed=len(spec['episodes'])-len(todo),elapsed_s=time.monotonic()-begin,verified=True)
        atomic(dest/'summary.json',info)
        print('PARTITION PASS',info,flush=True)

def validate(complete=False):
    plan,rows,recs,identity=load_plan()
    examples=[]
    count=0
    selected={next(i for i,r in rows.items() if r['batch']==b) for b in ('1','2','3','4')}
    for i,row in rows.items():
        r,new=record(row,original(row))
        assert r==recs[i]
        if complete:
            assert done(r,identity,verify=True),i
            vf,af,_=filepaths(i)
            v,d=cached(vf),cached(af)
            _,_,gold,inputs=base(row,r)
            for k,t in gold.items():same(d[k],t)
            for k,t in inputs.items():same(v[k],t)
        elif i in selected:
            bundle=prepare(row,r)
            check_rgb(bundle[0],bundle[3],bundle[-1])
            audit=bundle[-1]
            print('CPU PASS',audit,flush=True)
            examples.append(audit)
            del bundle
        count+=len(new)
    assert count==sum(x['new_windows'] for x in plan)
    totals=read(COVERAGE)['totals']
    verdict=dict(cpu_checked=True,generated_cache_verified=complete,totals=totals,
                 source_hash=identity,partitions=len(plan),examples=examples)
    atomic(ROOT/('complete.json' if complete else 'cpu-check.json'),verdict)
    print('PASS',totals,'generated_cache_verified',complete,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    assert __debug__
    if sys.argv[1:]==['--plan']:schedule()
    elif sys.argv[1:]==['--check']:validate()
    elif sys.argv[1:]==['--verify']:validate(complete=True)
    else:raise SystemExit('Choose --plan, --check, or --verify. GPU extraction uses night_generalist_dense.py.')

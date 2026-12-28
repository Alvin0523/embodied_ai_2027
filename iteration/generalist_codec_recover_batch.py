"""Finite staged CPU-only extraction on the 329 approved training recordings.

Meter every range before the request under a process-shared lock. The worker
counter used for per-episode reconciliation is process-local. An interrupted or
failed request is still charged, and the pilot ledger remains separate.
"""
import concurrent.futures,fcntl,hashlib,json,os,tempfile,sys,time,traceback
from pathlib import Path
from collections import Counter
import torch
import generalist_codec_recover_pilot as pilot
from generalist_archive_ranges import OUT,REV,read,name,table,MB,allowed
from generalist_codec_recover_check import PILOT
TARGET=OUT.parent/'recover-tree-batch'
CAP=30_000_000_000
VERSION='v15'
WORKERS=3
LEDGER=TARGET/'requests.jsonl'
local=0
current=None

def digest(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(path,item):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(item,allow_nan=False,indent=2))
    tmp.replace(path)
def spent():
    if not LEDGER.exists():return 0
    with LEDGER.open('r')as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        return sum(json.loads(row)['bytes']for row in f)
def meter(i=0,n=0,scope=''):
    global local
    assert __debug__ and allowed(TARGET) and allowed(OUT)
    if n:
        assert i==current and 0<n<=64*MB
        with LEDGER.open('a+')as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
            total=sum(json.loads(row)['bytes']for row in f)
            if total+n>CAP:raise RuntimeError('Additional range budget exhausted')
            rec=dict(episode=i,bytes=n,scope=scope,cumulative=total+n,time=time.time())
            f.write(json.dumps(rec)+'\n');f.flush();os.fsync(f.fileno())
            local+=n
    return local
def worker(i):
    global current,local
    current=i;local=0
    # Reuse the checked extractor in this isolated worker. Package and meter
    # are injected only here, never while importing other modules or processes.
    pilot.TARGET=TARGET
    pilot.meter=meter
    report=TARGET/'attempts'/f'{i}.json'
    assert not report.exists()
    try:
        status=pilot.one(i)
        assert status['bytes']==local
    except Exception as err:
        where=traceback.extract_tb(err.__traceback__)[-1]
        status=dict(episode=i,result='failed',bytes=local,error=type(err).__name__,
                    location=Path(where.filename).name+':'+str(where.lineno),
                    reason=str(err)[:155] if isinstance(err,(AssertionError,ValueError,KeyError,RuntimeError))else '')
    emit(report,status)
    return status
def plan():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and allowed(TARGET)
    assert len(read(PILOT/'verified-11.json'))==11
    selected={r['episode']for r in read(PILOT/'verified-11.json')}
    index=read(OUT.parent/'bar-v15/index.json')
    assert index['count']==732 and index['queries']==334615
    op={r['episode']for r in index['records'] if r['missing_fixture']}
    missing={int(p.stem)for p in (OUT/'attempts/indexed1').glob('*.json')}
    train={i for i,r in table()[0].items() if r['split']=='train'}
    assert len(op)==270 and len(missing)==70 and not op.intersection(missing)
    assert missing==train-{r['episode']for r in index['records']}
    assert len(selected&op)==8 and len(selected&missing)==3
    ids=(op|missing)-selected
    assert len(ids)==329 and ids.issubset(train)
    order=sorted(ids,key=lambda i:(i not in missing,i))
    for i in order:
        fn,row=name(i)
        assert row['split']=='train' and i!=1 and row['batch']!='2'
    files=['generalist_codec_recover_'+s for s in ('tree','pilot','check','batch')]
    files+=['generalist_archive_'+s for s in ('chunks','ranges','reduced')]
    files+=['geometry','generalist_codec_audit']
    paths=[Path('iteration')/(k+'.py') for k in files]
    paths+=[OUT.parent/'bar-v15/index.json',OUT.parent/'sync-v15/index.json',PILOT/'verified-11.json']
    return dict(split='train',revision=REV,cap=CAP,workers=WORKERS,ids=order,pilot_excluded=sorted(selected),
                pinned={str(p):digest(p)for p in paths})

def main():
    torch.set_num_threads(1)
    todo=plan()
    if sys.argv[1:]==['--check']:
        print('CPU-only plan',len(todo['ids']),todo['cap'],todo['pinned']);return
    assert sys.argv[1:]==['--run'] and not (TARGET/'plan.json').exists()
    assert not LEDGER.exists() and not (TARGET/'attempts').exists()
    emit(TARGET/'plan.json',todo)
    print('Beginning',len(todo['ids']),'workers',WORKERS,'limit',CAP,flush=True)
    start=time.monotonic()
    reports=[];counts=Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS)as pool:
        jobs=[pool.submit(worker,i)for i in todo['ids']]
        for f in concurrent.futures.as_completed(jobs):
            r=f.result();reports.append(r);counts[r['result']]+=1
            if r['result']=='failed':print('Miss',r,flush=True)
            if len(reports)<=3 or len(reports)%5==0 or len(reports)==len(jobs):
                progress=dict(processed=len(reports),total=len(jobs),counts=dict(counts),
                              bytes=spent(),seconds=round(time.monotonic()-start,1))
                emit(TARGET/'progress.json',progress);print(progress,flush=True)
    assert sorted(r['episode']for r in reports)==sorted(todo['ids'])
    assert spent()==sum(r['bytes']for r in reports)<=CAP
    assert all(digest(Path(path))==v for path,v in todo['pinned'].items())
    emit(TARGET/'completed.json',dict(progress=progress,reports=reports))
    print('FINISHED',progress,flush=True)
if __name__=='__main__':main()

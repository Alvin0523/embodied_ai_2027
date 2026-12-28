"""One bounded retry for unresolved training IDs, charged to the original 30 GB envelope."""
from pathlib import Path
import sys,os,re,json,io,time,tarfile,zlib,concurrent.futures
import torch
import generalist_codec_recover_pilot as pilot
import generalist_codec_recover_batch as batch
from generalist_codec_recover_snapshot import completed,RECOVERY
from generalist_archive_ranges import MB,REV,read,sha,get,inflate,allowed
from generalist_archive_chunks import Watch,insert,segments,h5py
from generalist_archive_reduced import _read
from generalist_codec_recover_tree import decode
from collections import Counter

RETRY=RECOVERY/'retry'
TOTAL=30_000_000_000
RECORD=320*MB
def fill(src,note,hole):
    i=note['episode'];at,length=hole;size=note['size'];total=note['archive_size']
    assert length>0 and 0<=at<=size-length
    prefix=at<51*MB
    suffix=size-at<52*MB
    if prefix:
        lo=0;hi=min(63*MB,at+max(5*MB,length))
    elif suffix:
        lo=total-min(63*MB,size-at+7*MB);hi=total
    else:
        center=at*total//size
        margin=min(30*MB,max(14*MB,abs(size-total)//3+7*MB))
        lo=max(0,center-margin);hi=min(total,center+margin)
    assert 0<=lo<hi<=total and hi-lo<=64*MB and note['bytes_transfer']+hi-lo<=RECORD
    pilot.meter(i,hi-lo,'prefix' if prefix else 'suffix' if suffix else 'middle')
    c,t=get(note['archive'],lo,hi)
    assert t==total and len(c)==hi-lo
    if prefix:
        z=zlib.decompressobj(31);header=z.decompress(c,90*MB)
        with tarfile.open(fileobj=io.BytesIO(header),mode='r:')as f:
            e=next(x for x in f if x.isfile())
        assert e.size==size and Path(e.name).name=='galbot_success.hdf5'
        raw=header[e.offset_data:];origin=0;proof={'prefix':True}
    elif suffix:
        it=inflate(c);one=next(it,None);two=next(it,None)
        assert one and two and one[2]==two[2] and one[0]<two[0] and one[1].endswith(two[1])
        raw=two[1][:-note['tar_remainder']];origin=size-len(raw);proof={'suffix':True}
    else:
        try:
            origin,raw,proof=decode(c)
        except ValueError as er:
            if not str(er).startswith('No two independently'):raise
            it=segments(c);one=next(it,None);two=next(it,None)
            assert one and two and one[0]<two[0] and one[2]<two[2]
            assert one[1].endswith(two[1]) and one[2]+len(one[1])==two[2]+len(two[1])
            _,raw,origin,_=two
            proof=dict(starts=[one[0],two[0]],origins=[one[2],two[2]],heap_votes=[one[3],two[3]])
        assert origin+65536<at and at+length+65536<origin+len(raw)
    assert origin<=at and at+length<=origin+len(raw)
    entry=dict(request=[lo,hi],target=[at,length],position=origin,count=len(raw),
               request_bytes=len(c),sha256=sha(c),decoded_sha256=sha(raw),**proof)
    note.setdefault('extras',[]).append(entry);note['bytes_transfer']+=len(c)
    insert(src,note,origin,raw)
def restore(src,note,n):
    for attempt in range(11):
        hole=None
        with Watch(src,note['ranges'])as f:
            try:
                arrays,attrs,cov=_read(f,note['ranges'],n)
                if cov[pilot.FIX]['holes']:
                    with h5py.File(src,'r')as h:
                        ds=h['data/demo_0/'+pilot.FIX]
                        for j in range(ds.id.get_num_chunks()):
                            z=ds.id.get_chunk_info(j);a,b=z.byte_offset,z.size
                            if not any(x<=a and a+b<=y for x,y in note['ranges']):
                                hole=(a,b);break
                        assert hole
                else:
                    assert pilot.FIX in arrays
                    return
            except (ValueError,KeyError,RuntimeError,OSError)as er:
                location=re.search(r'Uncovered HDF5 block .+ \[(\d+), (\d+)\)',str(er))
                if location:hole=(int(location[1]),int(location[2])-int(location[1]))
                elif f.missing:hole=f.missing[0]
                else:raise
        if attempt>=10:break
        fill(src,note,hole)
    raise ValueError('10 additional verified ranges exhausted')
def setup(cap):
    batch.TARGET=RETRY
    batch.LEDGER=RETRY/'requests.jsonl'
    batch.CAP=cap
    pilot.recover=restore
def work(i,cap):
    setup(cap)
    return batch.worker(i)
def main():
    assert __debug__ and sys.argv[1:]==['--run'] and allowed(RETRY) and not RETRY.exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    done,spent=completed(RECOVERY);cap=TOTAL-spent
    reports=read(RECOVERY/'completed.json')['reports']
    todo=sorted(r['episode']for r in reports if r['result']=='failed')
    assert len(todo)+len(done)==329 and not set(todo).intersection(done)
    assert all(not (RECOVERY/'compact'/str(i)/'source.json').exists()for i in todo)
    files=[Path(__file__),Path(__file__).with_name('generalist_codec_recover_snapshot.py'),
           RECOVERY/'plan.json',RECOVERY/'completed.json',RECOVERY/'requests.jsonl']
    pinned={str(p):batch.digest(p)for p in files}
    setup(cap)
    manifest=dict(ids=todo,split='train',revision=REV,workers=3,cap=cap,prior=spent,per_episode=RECORD,pinned=pinned)
    batch.emit(RETRY/'plan.json',manifest)
    print('Retrying',len(todo),'remaining bytes',cap,flush=True)
    counts=Counter();results=[];start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3)as pool:
        jobs=[pool.submit(work,i,cap)for i in todo]
        for future in concurrent.futures.as_completed(jobs):
            r=future.result();counts[r['result']]+=1;results.append(r)
            print('Retry',r,'cumulative',spent+batch.spent(),flush=True)
    assert spent+batch.spent()<=TOTAL and batch.spent()==sum(r['bytes']for r in results)
    assert all(batch.digest(Path(path))==digest for path,digest in pinned.items())
    d=dict(processed=len(results),total=len(todo),counts=dict(counts),bytes=batch.spent(),
           combined=spent+batch.spent(),seconds=round(time.monotonic()-start,1))
    batch.emit(RETRY/'completed.json',dict(progress=d,reports=results));print('Completed retry',d,flush=True)
if __name__=='__main__':main()

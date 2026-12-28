"""Conservative, metered TRAIN-only extraction. Never overwrite previous archives or labels."""
import fcntl,json,os,tempfile,re,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
from generalist_archive_ranges import OUT,ROOT,REV,name,extract,get,sha,read,MB,allowed
from generalist_archive_reduced import _read,pack
from generalist_archive_chunks import Watch,cover,insert,h5py,segments
from generalist_codec_recover_tree import decode

TARGET=OUT.parent/'recover-tree-pilot'
CAP=1_000_000_000
FIX='states/articulation/Chamber001_01/root_pose'
LEASE=TARGET/'meter.jsonl'
def digest(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def meter(i=0,n=0,scope='status'):
    assert __debug__ and allowed(TARGET) and allowed(OUT)
    with LEASE.open('a+')as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX);f.seek(0)
        spent=sum(json.loads(row)['bytes']for row in f)
        if n:
            if not 0<n<=64*MB or n+spent>CAP:raise RuntimeError('1 GB hard pilot cap')
            f.write(json.dumps(dict(episode=i,bytes=n,scope=scope,cumulative=spent+n,time=time.time()))+'\n')
            f.flush();os.fsync(f.fileno())
        return spent+n

def publish(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x')as f:json.dump(obj,f,indent=2,allow_nan=False)

def restore(src,note,hole):
    i=note['episode'];at,length=hole
    extent=note['size'];total=note['archive_size']
    assert 0<length and 0<at<=extent-length
    assert note['bytes_transfer']<148*MB,'episode pilot bound'
    if at<51*MB and note['ranges'][0][1]<at+length:
        amount=min(63*MB,at+max(4*MB,length))
        meter(i,amount,'prefix')
        return cover(src,note,hole)
    if extent-at<52*MB:
        amount=min(63*MB,extent-at+7*MB)
        meter(i,amount,'suffix')
        return cover(src,note,hole)
    # Estimated 1:1 mapping chooses only a *request location*. The absolute placement
    # must be proved independently by reciprocal HDF5 links and overlapping inflations.
    center=at*total//extent
    margin=max(11*MB,min(24*MB,abs(extent-total)//3+7*MB))
    lo,hi=max(0,center-margin),min(total,center+margin)
    assert 0<lo<hi<total and hi-lo<64*MB
    meter(i,hi-lo,'middle')
    c,t=get(note['archive'],lo,hi)
    assert t==total and len(c)==hi-lo
    try:
        origin,data,checks=decode(c)
    except ValueError as er:
        if not str(er).startswith('No two independently'):raise
        # Accept only the pre-existing two-decode HEAP proof if available.
        it=segments(c);one=next(it,None);two=next(it,None)
        assert one and two,'no reciprocal TREE or HEAP agreement'
        assert one[2]<two[2] and one[1].endswith(two[1])
        assert one[2]+len(one[1])==two[2]+len(two[1])
        _,data,origin,_=two
        checks=dict(starts=[one[0],two[0]],origins=[one[2],two[2]],heap_votes=[one[3],two[3]])
    assert origin+65536<at and at+length+65536<origin+len(data),'outside verified middle'
    extra=dict(request=[lo,hi],target=[at,length],position=origin,count=len(data),
               request_bytes=len(c),sha256=sha(c),decoded_sha256=sha(data),**checks)
    note.setdefault('extras',[]).append(extra);note['bytes_transfer']+=len(c)
    insert(src,note,origin,data)

def recover(src,note,n):
    # Explicit fixture holes are now requested too, even if an older reduced read
    # could have accepted a partial mask. Require all 7 channels from every row.
    for attempt in range(7):
        hole=None
        with Watch(src,note['ranges'])as f:
            try:
                arrays,attrs,cov=_read(f,note['ranges'],n)
                if cov[FIX]['holes']:
                    with h5py.File(src,'r')as h:
                        d=h['data/demo_0/'+FIX]
                        for j in range(d.id.get_num_chunks()):
                            c=d.id.get_chunk_info(j);a,b=c.byte_offset,c.size
                            if not any(lo<=a and a+b<=hi for lo,hi in note['ranges']):
                                hole=(a,b);break
                        assert hole
                else:
                    assert FIX in arrays
                    return
            except (ValueError,KeyError,RuntimeError,OSError)as er:
                loc=re.search(r'Uncovered HDF5 block .+ \[(\d+), (\d+)\)',str(er))
                if loc:hole=(int(loc[1]),int(loc[2])-int(loc[1]))
                elif f.missing:hole=f.missing[0]
                else:raise
        if attempt>=6:break
        restore(src,note,hole)
    raise ValueError('bounded recovery exhausted')

def compare(i,proof,compact):
    old=OUT/'compact'/str(i)/'source.json'
    if not old.exists():return 'new'
    prior=read(old);src=old.parent/'galbot_success.hdf5'
    assert digest(src)==prior['sha256']
    for key in ('episode','split','frames','action_hash','q_sha256','offset','source_frames'):
        assert prior[key]==proof[key]
    with h5py.File(src,'r')as f,h5py.File(compact,'r')as g:
        a=f['data/demo_0'];b=g['data/demo_0']
        valid=a[FIX+'_mask'][()]
        assert (~valid).any()
        for name in proof['keys']:
            left=a[name][()] if name!=FIX else a[FIX+'_verified'][()][valid]
            right=b[name][()] if name!=FIX else b[FIX][()][valid]
            assert left.tobytes()==right.tobytes(),name
    return 'upgraded'

def one(i):
    fn,row=name(i);assert row['split']=='train' and i!=1
    index=read(OUT.parent/'bar-v15/index.json')
    records={r['episode']:r for r in index['records']}
    known=records.get(i)
    assert (known and known['missing_fixture']>0) or (known is None and
             (OUT/'attempts/indexed1'/f'{i}.json').exists())
    target=TARGET/'compact'/str(i)
    assert not target.exists()
    total_before=meter()
    n=int(row['frames'])
    prefix=3;suffix=min(39,max(15,n//410+6))
    with tempfile.TemporaryDirectory(prefix='measured-check-',dir='/tmp')as tmp:
        sparse=Path(tmp)/f'{i}.hdf5';src=Path(tmp)/'galbot_success.hdf5'
        meter(i,(prefix+suffix)*MB,'initial')
        note=extract(i,sparse,prefix_mb=prefix,suffix_mb=suffix)
        assert note['revision']==REV and note['archive']==fn and note['episode']==i
        recover(sparse,note,n)
        assert meter()-total_before==note['bytes_transfer']
        rec=pack(i,sparse,src)
        assert rec['measured_fixture_rows']==rec['source_frames']
        result=compare(i,rec,src)
        target.mkdir(parents=True)
        data=src.read_bytes();assert sha(data)==rec['sha256']
        with (target/src.name).open('xb')as dest:dest.write(data)
        rec.update(archive_ranges=note,filename=fn,revision=REV,partial_archive=True,
                   files={src.name:dict(size=rec['bytes'],sha256=rec['sha256'])},
                   recovery=result,recovery_code=sha(Path(__file__).read_bytes()))
        publish(target/'source.json',rec)
        return dict(episode=i,result=result,bytes=note['bytes_transfer'],frames=n,
                    requests=len(note.get('extras',[])),fk=rec['max_fk_error'],
                    tree_windows=sum('tree_checks'in z for z in note.get('extras',[])))
def main():
    if not __debug__:raise RuntimeError('validation assertions required')
    torch.set_num_threads(1)
    assert len(read(TARGET/'local.json')['controls'])==10
    for x in sys.argv[1:]:
        i=int(x)
        if meter()+18*MB>CAP:break
        report=TARGET/'attempts'/f'{i}.json'
        assert not report.exists()
        start=meter()
        try:
            status=one(i)
        except Exception as err:
            import traceback
            where=traceback.extract_tb(err.__traceback__)[-1]
            status=dict(episode=i,result='failed',bytes=meter()-start,error=type(err).__name__,
                  location=Path(where.filename).name+':'+str(where.lineno),
                  reason=str(err)[:138] if isinstance(err,(AssertionError,ValueError,KeyError,RuntimeError))else '')
        publish(report,status)
        print(status,'meter',meter(),flush=True)
if __name__=='__main__':main()

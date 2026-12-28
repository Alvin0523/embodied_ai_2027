"""Recover missing training-state metadata from partial official dataset archives.
Require matching independent, frequent internal HDF5 location references.
No positions or actions are interpolated. Reject any ambiguous ranges.
"""
from collections import Counter
import sys,io,re,tempfile,struct,zlib,json
from pathlib import Path
from generalist_archive_ranges import (name,sha,REV,MB,OUT,ROOT,read,allowed,extract,offsets,get)
from generalist_archive_reduced import pack,_read
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
class Watch(io.FileIO):
    def __init__(self,src,ranges):
        super().__init__(str(src),'rb')
        self.missing=[]
        self.valid=ranges
    def readinto(self,v):
        at=self.tell()
        if not any(a<=at and at+len(v)<=b for a,b in self.valid):
            self.missing.append((at,len(v)))
        return super().readinto(v)

def locate(data):
    # Version 0 local heap headers contain the absolute offset of their
    # data segment. Require many independent inline heap references, as
    # some expandable heaps have moved to another address.
    votes=Counter()
    for m in re.finditer(b'HEAP\\x00\\x00\\x00\\x00',data):
        at=m.start()
        if at+40>len(data):continue
        size,free,ptr=struct.unpack_from('<3Q',data,at+8)
        if (size>=32 and size<4*MB and size%8==0 and ptr>at+32 and
            (free<size or free==2**64-1) and data[at+32:at+40]==bytes(8)):
            votes[ptr-at-32]+=1
    if not votes:return None
    origin,n=votes.most_common(1)[0]
    if n<4 or n*2<=sum(votes.values()):return None
    return origin,n

def segments(blob):
    links=offsets(blob)
    calls=0
    for a,b in links.items():
        if b not in links or a<0 or blob[b]!=0:continue
        k=links[b]
        if k-a<=32778:continue
        calls+=1
        if calls>6:break
        try:
            z=zlib.decompressobj(-15,zdict=(blob[a+5:b]+blob[b+5:k])[-32768:])
            raw=z.decompress(blob[k:],76*MB)
            if z.unconsumed_tail or len(raw)<MB:continue
            located=locate(raw)
            if located:yield (k,raw,*located)
        except zlib.error:continue

def insert(src,note,position,data):
    start=position;end=start+len(data)
    assert 0<=start<end<=note['size']
    with src.open('r+b')as f:
        for a,b in note['ranges']:
            lo=max(a,start);hi=min(b,end)
            if lo<hi:
                f.seek(lo)
                assert f.read(hi-lo)==data[lo-start:hi-start], 'inconsistent overlap'
        f.seek(start);f.write(data)
    merged=[]
    for a,b in sorted(note['ranges']+[[start,end]]):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    note['ranges']=merged
    with src.open('rb')as f:
        hashes=[]
        for a,b in merged:
            f.seek(a);hashes.append(sha(f.read(b-a)))
        note['ranges_sha256']=hashes
    src.with_suffix('.ranges.json').write_text(json.dumps(note,indent=2))

def cover(src,note,hole):
    at,length=hole
    fn=note['archive'];total=note['archive_size']
    extra=note.setdefault('extras',[])
    assert sum(t['request_bytes']for t in extra)<96*MB
    if at<51*MB and note['ranges'][0][1]<at+length:
        size=min(63*MB,at+max(4*MB,length))
        c,t=get(fn,0,size)
        assert t==total
        h=zlib.decompressobj(31).decompress(c,90*MB)
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(h),mode='r:')as tar:
            e=next(e for e in tar if e.isfile())
        assert e.size==note['size'] and Path(e.name).name=='galbot_success.hdf5'
        data=h[e.offset_data:]
        origin=0
        assert len(data)>=at+length
        entry=dict(request=[0,size],prefix=True)
    elif note['size']-at<52*MB:
        from generalist_archive_ranges import inflate
        size=min(63*MB,note['size']-at+7*MB)
        c,t=get(fn,total-size,total)
        assert t==total
        it=inflate(c)
        one=next(it,None);two=next(it,None)
        assert one and two and one[1].endswith(two[1])
        data=two[1][:-note['tar_remainder']]
        origin=note['size']-len(data)
        assert origin<=at
        entry=dict(request=[total-size,total],suffix=True)
    else:
        estimate=note['size']-total
        left=min(43*MB,max(9*MB,estimate+5*MB))
        lo=max(0,at-left);hi=min(total,at+8*MB)
        assert hi-lo<64*MB
        c,t=get(fn,lo,hi)
        assert t==total
        segments_found=segments(c)
        one=next(segments_found,None)
        two=next(segments_found,None)
        assert one and two,'no independent metadata registration'
        assert one[2]<two[2] and one[1].endswith(two[1]) and one[2]+len(one[1])==two[2]+len(two[1])
        k,data,origin,votes=two
        assert origin+65536<at and at+length+65536<=origin+len(data),'unregistered block'
        entry=dict(request=[lo,hi],rolls=[one[0],k],origins=[one[2],origin],votes=[one[3],votes])
    entry.update(target=[at,length],position=origin,count=len(data),request_bytes=len(c),sha256=sha(c),decoded_sha256=sha(data))
    extra.append(entry);note['bytes_transfer']+=len(c)
    insert(src,note,origin,data)

def recover(i,src,note):
    rows=int(name(i)[1]['frames'])
    for attempt in range(5):
        hole=None
        with Watch(src,note['ranges'])as f:
            try:
                data,attrs,c=_read(f,note['ranges'],rows)
                del data
            except (ValueError,KeyError,RuntimeError,OSError) as err:
                loc=re.search(r'Uncovered HDF5 block .+ \[(\d+), (\d+)\)',str(err))
                if loc:hole=(int(loc[1]),int(loc[2])-int(loc[1]))
                elif not f.missing:raise
            if f.missing:hole=f.missing[0]
        if hole is None:return
        if attempt>=4:raise ValueError('insufficient metadata ranges')
        cover(src,note,hole)

def test(ids):
    for i in ids:
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            src=Path(tmp)/f'{i}.hdf5';dest=Path(tmp)/'verified.hdf5'
            try:
                note=extract(i,src,prefix_mb=3,suffix_mb=17)
                recover(i,src,note)
                q=pack(i,src,dest)
                print('PASS',i,q['offset'],q['frames'],q['measured_fixture_rows'],q['max_fk_error'],note['bytes_transfer'],[(a['target'],a.get('votes'))for a in note.get('extras',[])],flush=True)
            except Exception as e:
                print('FAILED',i,type(e).__name__,str(e)[:145]if isinstance(e,(KeyError,RuntimeError,NameError,ValueError,AssertionError))else '',flush=True)
if __name__=='__main__':test([6,38,94,145])

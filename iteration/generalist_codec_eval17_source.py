"""Read current public sensors only on the 49 pinned development episodes. Never fit any data."""
from pathlib import Path
import csv,hashlib,fcntl,os,sys,json,io,tarfile,tempfile,zlib,time
import numpy as np
from generalist_archive_ranges import get,inflate,REV,MB,sha,allowed
from generalist_archive_chunks import Watch,insert,segments,h5py
from generalist_archive_reduced import _extents
from generalist_codec_recover_tree import decode

ROOT=Path('out/recheck/generalist-render/public-dev-v17')
EVAL=ROOT/'evaluation-only'
LIMIT=4_000_000_000
PINS='74a504747b046e52d89e484a42fcc1974e7f81af41dd98ff6a98847bff6b74ee'
CODE='d7c3180c15fd343b67f2db57f71126c633a7182015acf3dcc02c037e567c068a'
SENSOR_KEYS={'joint_pos':(77,), 'eef_pos':(2,3), 'eef_quat':(2,4)}
H5=b'\x89HDF\r\n\x1a\n'

def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
    assert not p.exists()
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    os.link(tmp,p);tmp.unlink()

def manifest():
    if not __debug__:raise RuntimeError('Do not disable validation checks')
    assert Path('pilot/revision').read_text().strip()==REV
    assert digest(Path('iteration/generalist_odopublic_codec.py'))==CODE
    with Path('out/anchor-check/manifest.csv').open()as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='dev']
    assert sha(json.dumps([(r['episode'],r['batch'],r['frames'],r['action_hash'])for r in rows]).encode())==PINS
    assert len(rows)==49 and len({r['action_hash']for r in rows})==49 and sum(int(r['frames'])for r in rows)==233289
    available=set(read(Path('out/recheck/generalist/hf-files.json')))
    records={}
    for r in rows:
        i=int(r['episode'])
        m=read(Path(f'out/galbot-live/validated/{i:03}.json'))
        assert m['episode']==i and m['split']==r['split']=='dev' and m['frames']==int(r['frames'])
        path=Path(m['path'])
        assert path.parent.name=='batch'+r['batch'] and path.name.startswith('ChamberServiceTask_')
        fn='Roco_ChamberTask/batch'+r['batch']+'/'+path.name+'.tar.gz'
        assert fn in available and i not in records
        records[i]=dict(r,archive=fn,parquet_root=str(path))
    return records

def debit(i,n,scope):
    assert 0<n<=64*MB and allowed(ROOT)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'meter.jsonl').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        prior=sum(json.loads(line)['bytes']for line in f)
        if prior+n>LIMIT:raise RuntimeError('Dev-only read budget exhausted')
        f.write(json.dumps(dict(episode=i,bytes=n,scope=scope,cumulative=prior+n,time=time.time()))+'\n')
        f.flush();os.fsync(f.fileno())

def two_tails(blob):
    it=inflate(blob);one=next(it,None);two=next(it,None)
    assert one and two and one[2]==two[2] and one[0]<two[0] and one[1].endswith(two[1])
    assert two[1][-1024:]==bytes(1024)
    return two[1],two[2][1],[one[0],two[0]]

def h5_header(raw,archive):
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:')as f:
        entry=next(x for x in f if x.isfile())
    assert Path(entry.name).parent.name==Path(archive).name[:-7]
    return entry

def read_inputs(src,ranges,n):
    # Fixed positive allowlist. No simulator state, scene data, image streams or
    # archived control fields are opened.
    arrays={};proof={}
    with h5py.File(src,'r')as h:
        def child(obj,name):
            assert isinstance(obj.get(name,getlink=True),h5py.HardLink),name
            return obj[name]
        g=child(child(h,'data'),'demo_0')
        T=int(g.attrs['num_samples'])
        assert n<=T<=n+5000
        obs=child(g,'obs')
        for k,tail in SENSOR_KEYS.items():
            ds=child(obs,k)
            assert isinstance(ds,h5py.Dataset) and ds.dtype==np.dtype('<f4') and ds.shape==(T,*tail)
            proof[k]=_extents(ds,ranges)
            arrays[k]=ds[()]
            assert np.isfinite(arrays[k]).all() and float(np.ptp(arrays[k],axis=0).max())>1.e-5
    assert np.abs(np.linalg.norm(arrays['eef_quat'],axis=-1)-1.).max()<1.e-4
    return arrays,proof

class Source:
    def __init__(self,i,src,local=False):
        self.row=manifest()[i];self.i=i;self.path=src
        self.archive=self.row['archive']
        self.local=Path('.cache/hub/datasets--sgeaichallenge--ecm2027_sim_data/snapshots')/REV/self.archive
        if not self.local.exists():
            if local:raise FileNotFoundError('No pinned local dev archive')
            self.local=None
        self.log=[];self.total=None;self.spent=0
    def fetch(self,a,b,why):
        assert 0<=a<b and b-a<=64*MB
        if self.total:assert b<=self.total and b-a<self.total
        if self.local is None:
            assert self.spent+b-a<=180*MB,'dev episode transfer limit'
            debit(self.i,b-a,why);self.spent+=b-a
            blob,t=get(self.archive,a,b)
        else:
            with self.local.open('rb')as f:
                f.seek(a);blob=f.read(b-a)
            t=self.local.stat().st_size
        assert len(blob)==b-a and t>len(blob) and (not self.total or t==self.total)
        self.total=t
        self.log.append(dict(range=[a,b],sha256=sha(blob),scope=why,local=self.local is not None))
        return blob
    def state_tail(self):
        # These files have the HDF5 record after a zip. Stay outside the full
        # zip or entire archive. Verify the internal HDF5 member's own tar header.
        first=self.fetch(0,128*1024,'tar-prefix')
        z=zlib.decompressobj(31).decompress(first,2*MB)
        entry=h5_header(z,self.archive)
        assert Path(entry.name).name=='galbot.zip' and entry.size>10*MB
        end=entry.offset_data+((entry.size+511)//512)*512
        lo=max(2*MB,end-7*MB)
        assert self.total<512*MB and 0<lo<self.total
        raw,tail_end,starts=two_tails(self.fetch(lo,self.total,'state-tail'))
        logical=tail_end-len(raw)
        found=[]
        for start in range(end+512,end+16385,512):
            at=start-logical
            if at<512 or raw[at:at+8]!=H5:continue
            header=tarfile.TarInfo.frombuf(raw[at-512:at],'utf-8','strict')
            assert header.isfile() and Path(header.name).name=='galbot_success.hdf5'
            assert Path(header.name).parent.name==Path(entry.name).parent.name
            assert 0<header.size<64*MB and 1024<=len(raw)-at-header.size<512*1024
            found.append(raw[at:at+header.size])
        assert len(found)==1
        self.path.write_bytes(found[0])
        return dict(size=len(found[0]),ranges=[[0,len(found[0])]],valid_suffixes=starts,bytes_transfer=self.spent)
    def fragmented(self):
        n=int(self.row['frames'])
        first=self.fetch(0,3*MB,'initial')
        start=zlib.decompressobj(31).decompress(first,64*MB)
        h=h5_header(start,self.archive)
        assert Path(h.name).name=='galbot_success.hdf5' and 100*MB<h.size<50*1024*MB
        initial=start[h.offset_data:]
        assert initial.startswith(H5)
        suffix=min(39,max(15,n//410+6))*MB
        raw,end,starts=two_tails(self.fetch(self.total-suffix,self.total,'tail'))
        remainder=(end-h.offset_data-h.size)%2**32
        assert 1024<=remainder<4*MB and remainder<len(raw)
        tail=raw[:-remainder]
        assert len(initial)<h.size-len(tail)
        with self.path.open('xb')as f:
            f.write(initial);f.seek(h.size-len(tail));f.write(tail)
        return dict(size=h.size,ranges=[[0,len(initial)],[h.size-len(tail),h.size]],
                    valid_suffixes=starts,remainder=remainder,bytes_transfer=self.spent)
    def cover(self,note,hole):
        at,length=hole;size=note['size']
        assert 0<at<=size-length and length>0
        tag={}
        if at<51*MB:
            c=self.fetch(0,min(63*MB,at+max(5*MB,length)),'extend-prefix')
            header=zlib.decompressobj(31).decompress(c,90*MB)
            h=h5_header(header,self.archive)
            assert h.size==size and Path(h.name).name=='galbot_success.hdf5'
            origin=0;raw=header[h.offset_data:]
        elif size-at<52*MB:
            b=self.total-min(63*MB,size-at+7*MB)
            tail,_,starts=two_tails(self.fetch(b,self.total,'extend-tail'))
            raw=tail[:-note['remainder']];origin=size-len(raw);tag['suffixes']=starts
        else:
            center=at*self.total//size;margin=min(25*MB,max(11*MB,abs(size-self.total)//3+7*MB))
            blob=self.fetch(max(0,center-margin),min(self.total,center+margin),'middle-metadata')
            try:origin,raw,tag=decode(blob)
            except ValueError as err:
                if not str(err).startswith('No two independently'):raise
                it=segments(blob);one=next(it,None);two=next(it,None)
                assert one and two and one[0]<two[0] and one[2]<two[2]
                assert one[1].endswith(two[1]) and one[2]+len(one[1])==two[2]+len(two[1])
                _,raw,origin,_=two;tag=dict(heap=[one[3],two[3]])
            assert origin+65536<at and at+length+65536<origin+len(raw)
        assert origin<=at and at+length<=origin+len(raw)
        note.setdefault('extras',[]).append(dict(target=hole,origin=origin,length=len(raw),sha256=sha(raw),**tag))
        insert(self.path,note,origin,raw)
    def collect(self):
        import re
        note=self.state_tail()if self.row['batch']=='2'else self.fragmented()
        for attempt in range(7):
            with Watch(self.path,note['ranges'])as f:
                try:
                    arrays,proof=read_inputs(f,note['ranges'],int(self.row['frames']))
                except (ValueError,KeyError,RuntimeError,OSError,AssertionError)as e:
                    loc=re.search(r'Uncovered HDF5 block .+ \[(\d+), (\d+)\)',str(e))
                    if loc:hole=(int(loc[1]),int(loc[2])-int(loc[1]))
                    elif f.missing:hole=f.missing[0]
                    else:raise
                else:
                    note.update(bytes_transfer=self.spent,coverage=proof,archive=self.archive,
                                requests=self.log,revision=REV,archive_size=self.total)
                    return arrays,note
            if attempt>=6:break
            self.cover(note,hole)
        raise ValueError('bounded development sensor ranges exhausted')

if __name__=='__main__':
    for i in [541,601]:
        with tempfile.TemporaryDirectory(dir='/tmp')as d:
            src=Source(i,Path(d)/'state.hdf5',local=True)
            a,m=src.collect()
            print(i,[x.shape for x in a.values()],m['bytes_transfer'])
            if i==541:
                p=Path('out/recheck/generalist-dev-original/541/galbot_success.hdf5')
                assert digest(p)==digest(src.path)
                print('541 independently matched local archive',digest(p))

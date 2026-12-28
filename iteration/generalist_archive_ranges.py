"""Development-time reader for training archives with large embedded recorded video.

Only authenticated standard byte ranges. Sparse files are NOT full recordings and
must only be used by the coverage-checked state exporter. No RGB is reconstructed.
"""
import csv,hashlib,httpx,io,json,os,struct,tarfile,time,zlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from night_start import allowed
from generalist_data import ROOT
MB=1024**2
OUT=ROOT.parent/'generalist-render/archives-v1'
REV='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
@lru_cache(maxsize=1)
def table():
    assert Path('pilot/revision').read_text().strip()==REV
    m={int(x['episode']):x for x in csv.DictReader(open('out/anchor-check/manifest.csv')) if x['split']=='train'}
    assert len(m)==802
    return m,read(ROOT/'hf-files.json')
def name(i):
    manifest,index=table()
    m=manifest[i]
    ix=read(Path(f'out/galbot-live/validated/{i:03}.json'))
    assert m['split']==ix['split']=='train' and ix['episode']==i
    assert m['batch'] in ('1','3','4') and int(m['frames'])==ix['frames']
    fn='Roco_ChamberTask/batch'+m['batch']+'/'+Path(ix['path']).name+'.tar.gz'
    assert fn in index
    return fn,m
def get(fn,start,end,local=None):
    assert allowed(ROOT) and allowed(OUT)
    if local:
        total=local.stat().st_size
        end=end if end else total
        start=start if start>=0 else total+start
        with local.open('rb') as f:
            f.seek(start);b=f.read(end-start)
        return b,total
    url=hf_hub_url(repo_id='sgeaichallenge/ecm2027_sim_data',repo_type='dataset',filename=fn,revision=REV)
    requested=str(start) if start<0 else str(start)+'-'+str(end-1)
    size=-start if start<0 else end-start
    assert 0<size<=64*MB
    with httpx.stream('GET',url,headers={**build_hf_headers(),'Range':'bytes='+requested,'Accept-Encoding':'identity'},
                      timeout=40,follow_redirects=True) as s:
        assert s.status_code==206,('range status',s.status_code)
        span=s.headers.get('Content-Range','')
        total=int(span.partition('/')[2])
        lo=start if start>=0 else total+start
        assert span==f'bytes {lo}-{lo+size-1}/{total}',span
        data=bytearray()
        for c in s.iter_raw(chunk_size=131072):
            assert len(data)+len(c)<=size
            data.extend(c)
    assert len(data)==size
    return bytes(data),total
def offsets(b):
 m=np.frombuffer(b,np.uint8)
 lo,=np.where(((m[:-3]^m[2:-1])==255)&((m[1:-2]^m[3:])==255))
 ret={}
 for a in lo.tolist():
  l=int(m[a])+(int(m[a+1])<<8)
  if l>=2048 and a+4+l<len(b):ret[a-1]=a+4+l
 return ret
def inflate(b):
 o=offsets(b)
 for i,j in o.items():
  if j not in o:continue
  try:
   k=o[j]
   if k-i<=32768+10 or i<0 or b[j]!=0:continue
   d=zlib.decompressobj(-15,zdict=(b[i+5:j]+b[j+5:k])[-32768:])
   z=d.decompress(b[k:],96*1024**2)
   if d.eof and len(d.unused_data)==8:
    yield (k,z,struct.unpack('<2I',d.unused_data))
  except zlib.error:pass

def extract(i,path,prefix_mb=3,suffix_mb=14,local=None):
    assert path.suffix=='.hdf5' and not path.exists()
    fn,m=name(i)
    if local is not None:assert i==1 and str(local)=='pilot/episode1.tar.gz'
    else:assert i!=1
    hb,total=get(fn,0,prefix_mb*MB,local)
    initial=zlib.decompressobj(31).decompress(hb,64*MB)
    with tarfile.open(fileobj=io.BytesIO(initial),mode='r:')as t:
        e=next(e for e in t if e.isfile())
        assert Path(e.name).name=='galbot_success.hdf5' and 100*MB<e.size<50*1024*MB
        start,size=e.offset_data,e.size
    a=initial[start:]
    assert a[:8]==b'\x89HDF\r\n\x1a\n'
    tb,other=get(fn,total-suffix_mb*MB,total,local)
    assert total==other
    it=inflate(tb)
    one=next(it,None);two=next(it,None)
    assert one and two,'missing two independent JPEG range starts'
    k,z,(_,end)=one;k2,z2,(_,end2)=two
    assert end==end2 and k2>k and len(z)>len(z2)>1048576 and z.endswith(z2)
    # Gzip ISIZE is the uncompressed size modulo 2**32. Require a small
    # non-video tar remainder after the HDF5 member and valid end markers.
    rem=(end-(start+size))%(2**32)
    assert 1024<=rem<4*MB and rem<len(z2)
    assert z[-1024:]==bytes(1024)
    tail=z2[:-rem]
    assert len(a)<size-len(tail)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    with tmp.open('wb')as f:
        f.write(a);f.seek(size-len(tail));f.write(tail)
    assert tmp.stat().st_size==size
    note=dict(episode=i,action_hash=m['action_hash'],split='train',size=size,ranges=[[0,len(a)],[size-len(tail),size]],
        revision=REV,archive=fn,archive_size=total,partial=True,bytes_transfer=len(hb)+len(tb),
        input_sha256=[sha(hb),sha(tb)],ranges_sha256=[sha(a),sha(tail)],valid_suffixes=[k,k2],tar_remainder=rem)
    tmp.replace(path)
    path.with_suffix('.ranges.json').write_text(json.dumps(note,indent=2))
    return note

if __name__=='__main__':
    for i in [1,306,533,612]:
        path=OUT/'probe'/f'{i}.hdf5'
        if path.exists():continue
        try:
            n=extract(i,path,local=Path('pilot/episode1.tar.gz') if i==1 else None)
            print('ranges',i,n['ranges'],n['tar_remainder'],flush=True)
            import h5py
            with h5py.File(path,'r')as f:
                x=f['data/demo_0']
                print('metadata',list(x),x['actions'].shape,float(x['actions'][0,0]),
                      float(x['obs/joint_pos'][-1,0]),list(x['states']),flush=True)
        except Exception as ex:
            print(i,'probe',type(ex).__name__,str(ex)[:100] if isinstance(ex,(AssertionError,KeyError,ValueError))else '',flush=True)

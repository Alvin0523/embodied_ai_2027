"""Bounded official training-archive import, partial HTTP reads, non-image arrays only."""
import os,sys,tempfile,hashlib,time,concurrent.futures,json
from pathlib import Path
import torch
torch.set_num_threads(1)
from generalist_archive_ranges import OUT,ROOT,extract,name,table,allowed,read,REV
from generalist_archive_reduced import pack
from generalist_codec_audit import train_rows
TARGET=OUT/'compact'
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False));q.replace(p)
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def describe(ex):
    return type(ex).__name__+(' '+str(ex)[:164] if isinstance(ex,(AssertionError,ValueError,KeyError,RuntimeError))else '')
def one(i,variant):
    assert allowed(ROOT) and allowed(OUT)
    fn,row=name(i)
    dest=TARGET/str(i)/'galbot_success.hdf5'
    stamp=dest.parent/'source.json'
    if stamp.exists():
        d=read(stamp)
        assert d['action_hash']==row['action_hash'] and d['sha256']==digest(dest)
        return 'done',i,0
    assert not dest.exists(),i
    err=read(OUT/'attempts/first'/f'{i}.json')['reason']
    first=3 if 'Uncovered HDF5 block' in err else (26 if int(row['frames'])<6400 else 34)
    last=min(62,max(15,int(row['frames'])//410+6))
    try:
        with tempfile.TemporaryDirectory(prefix='galbot-train-crop-',dir='/tmp')as tmp:
            probe=OUT/'probe'/f'{i}.hdf5'
            if probe.exists() and variant!='expanded':
                src=probe;note=read(src.with_suffix('.ranges.json'))
            else:
                src=Path(tmp)/f'{i}.hdf5'
                note=extract(i,src,prefix_mb=first,suffix_mb=last)
            info=pack(i,src,dest)
            info.update(archive_ranges=note,filename=fn,revision=REV,partial_archive=True,
                        files={'galbot_success.hdf5':dict(size=info['bytes'],sha256=info['sha256'])})
            write(stamp,info)
        return 'saved',i,note['bytes_transfer']
    except Exception as ex:
        msg=describe(ex)
        write(OUT/'attempts'/variant/f'{i}.json',dict(episode=i,reason=msg,first=first,last=last))
        return 'missing',i,msg
def main():
    variant=sys.argv[1]
    assert variant.startswith('state') and variant[5:].isdigit()
    assert not (OUT/('plan-'+variant+'.json')).exists()
    rows={int(r['episode']):r for r in train_rows() if int(r['episode'])!=1 and r['batch']!='2'}
    assert len(rows)==586 and all(r['split']=='train'for r in rows.values())
    done={i for f in OUT.glob('plan-state*.json')for i in read(f)['ids']}
    ids=sorted(int(p.stem)for p in (OUT/'attempts/first').glob('*.json') if int(p.stem) not in done and not (TARGET/p.stem/'source.json').exists())
    assert ids and len(ids)==len(set(ids))
    assert all(i in rows for i in ids)
    inputs=[Path('iteration')/(s+'.py')for s in ['generalist_archive_rescue','generalist_archive_ranges','generalist_archive_reduced','generalist_codec_audit','geometry']]
    write(OUT/('plan-'+variant+'.json'),dict(split='train',ids=ids,revision=REV,code={str(p):digest(p) for p in inputs}))
    table();start=time.time()
    sent=done=failed=0
    from functools import partial
    print('Starting',variant,len(ids),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for k,(state,i,value) in enumerate(pool.map(partial(one,variant=variant),ids)):
            if state=='missing':
                print('missing',i,value,flush=True);failed+=1
            else:sent+=value;done+=1
            if k<4 or (k+1)%10==0 or k==len(ids)-1:
                progress=dict(processed=k+1,total=len(ids),saved=done,missing=failed,successful_bytes=sent,elapsed=round(time.time()-start,1))
                write(OUT/('progress-'+variant+'.json'),progress)
                print(progress,flush=True)
    print('FINISHED',done,failed,flush=True)
if __name__=='__main__':main()

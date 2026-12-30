"""Stage pinned demonstration files on shared storage and publish only validated records."""
from pathlib import Path
import os,json,time,hashlib,itertools,fcntl,contextlib
import numpy as np,pyarrow.parquet as pq,av
from huggingface_hub import HfApi,hf_hub_download
from pilot_data import REPO
base=Path('out/galbot-live')
lock=open(base/'data.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
rev=Path('pilot/revision').read_text().strip()
assert rev=='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
def publish(p,d):
    tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(d,indent=1))
    tmp.replace(p)
def stage():
    paths=HfApi().list_repo_files(REPO,repo_type='dataset',revision=rev)
    folders=sorted(x[:-15] for x in paths if x.startswith('Roco_ChamberTask_LeRobot_v30/') and x.endswith('/meta/info.json'))
    old=[x['path'] for x in json.loads(Path('pilot/expanded-audit.json').read_text())]
    assert folders[:64]==old and len(folders)==900
    rest=[[x for x in folders if f'/batch{b}/' in x and x not in old] for b in (3,4,1,2)]
    folders=old+[f for row in itertools.zip_longest(*rest) for f in row if f]
    publish(base/'manifest.json',folders)
    seen=set()
    for i,sub in enumerate(folders):
        if (base/'STOP').exists() or time.time()>float((base/'deadline').read_text()):return
        dst=base/'validated'/f'{i:03}.json'
        if dst.exists():
            seen.add(json.loads(dst.read_text())['signature']);continue
        try:
            loc=Path('pilot/data') if i<64 else base/'data'
            needed=[x for x in paths if x.startswith(sub+'/') and ('/data/' in x or x.endswith(('.mp4','/meta/info.json','/meta/tasks.parquet')))]
            for fn in needed:
                if not (loc/fn).is_file():
                    hf_hub_download(REPO,fn,repo_type='dataset',revision=rev,local_dir=loc)
            p=loc/sub
            data=list((p/'data').rglob('*.parquet'))
            assert len(data)==1
            tab=pq.read_table(data[0],columns=['action','observation.state','timestamp'])
            a,s=(np.stack(tab.column(c).to_numpy()) for c in ('action','observation.state'))
            assert a.shape==(len(tab),20) and s.shape==(len(tab),77) and len(a)>50
            assert all(np.isfinite(z).all() and np.ptp(z,axis=0).max()>1e-4 for z in (a,s))
            assert (np.abs(np.diff(s,axis=0)).max(1)>1e-7).mean()>.5
            sig=hashlib.sha256(a.tobytes()).hexdigest()
            if sig in seen:raise ValueError('duplicate actions')
            fps=json.loads((p/'meta/info.json').read_text())['fps']
            assert np.allclose(tab.column('timestamp').to_numpy(),np.arange(len(a))/fps,atol=.001)
            cams=list((p/'videos').rglob('*.mp4'))
            assert len(cams)==3
            for v in cams:
                with av.open(str(v)) as movie:
                    stream=movie.streams.video[0]
                    assert stream.frames==len(a) and abs(float(stream.average_rate)-fps)<.01
                    next(movie.decode(video=0))
            split='train' if i<48 else 'dev' if i<56 else 'test' if i<64 else ('test' if i%20==0 else 'dev' if i%20==1 else 'train')
            publish(dst,dict(episode=i,path=str(p),split=split,frames=len(a),signature=sig,fps=fps))
            seen.add(sig)
            print('Validated',i,split,len(a),fps,flush=True)
        except Exception as e:
            print('Skipped',i,type(e).__name__,str(e)[:120],flush=True)
            if i>=10 and len(seen)<1:raise
            if 'HTTP' in type(e).__name__:time.sleep(15)
if __name__=='__main__':stage()

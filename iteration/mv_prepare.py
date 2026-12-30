"""Align two additional RGB views to the existing pickup windows. No simulation outcomes."""
from contact_frames import R,index
from ground_data import load,mark,CAMS,cv2,av
from pathlib import Path
import numpy as np,os,hashlib
D=Path('out/finish/multiview')
def prepare(row):
    ep=int(row['episode'])
    source=R/'samples'/f'{ep:03d}.npz'
    dst=D/'views'/source.name
    if dst.exists():return
    root,a,_=load(ep)
    assert hashlib.sha256(a.tobytes()).hexdigest()==row['action_hash']
    with np.load(source) as v:
        offset=v['delta'];t=mark(a)[2]+offset
        assert np.array_equal(v['prev'],a[t-1]) and np.array_equal(v['y'][:,0],a[t])
    pics=[]
    for name in CAMS[:2]:
        path=next((root/'videos'/('observation.images.'+name)).rglob("*.mp4"))
        with av.open(str(path)) as stream:
            track=stream.streams.video[0];track.thread_count=2
            stream.seek(int(max(0,t[0]-2)/(30*track.time_base)),stream=track,backward=True)
            images=[]
            for f in stream.decode(video=0):
                ft=round(f.pts*track.time_base*30)
                if ft==t[len(images)]:
                    images.append(cv2.resize(f.to_ndarray(format='rgb24'),(72,72),interpolation=cv2.INTER_AREA))
                    if len(images)==len(t):break
            assert len(images)==len(t),(ep,name,len(images),len(t))
            pics.append(np.stack(images))
    tmp=dst.with_suffix('.tmp.npz')
    np.savez(tmp,extra=np.stack(pics,1),offset=offset,ep=ep,dev=row['split']=='dev')
    tmp.replace(dst)
if __name__=='__main__':
    cv2.setNumThreads(1)
    rows=index()
    assert len(rows)==851 and all(r['split'] in ('dev','train') for r in rows)
    sel=rows[int(os.environ['SLURM_ARRAY_TASK_ID'])::8]
    for k,r in enumerate(sel):
        if (D/'STOP').exists():break
        prepare(r)
        if k%20==0:print(k,flush=True)
    print('completed',len(sel))

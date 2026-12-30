"""Replay frozen, live lidar-free baseline on the exact head-camera prefixes."""
from concurrent.futures import ProcessPoolExecutor
import os,cv2,numpy as np,json,sys,av
from pathlib import Path
from additional_lid import MoreViews,visual,region
from settled_lid import SettledEvidence
from night_lid_data import D,read,allowed,view
def extract(x):
    i,spec=x
    cv2.setNumThreads(1)
    assert allowed(D)
    path=D/'replay'/f'{i:04d}.npz'
    if path.is_file():
        with np.load(path) as z:
            assert z['audit'].shape==(spec['frames']//4,9)
        return True
    g=MoreViews()
    g.min_quiet=10;g.min_mean=.76
    src=Path(spec['folder'])
    with np.load(D/'views'/f'{i:04d}.npz') as z:
        im=z['im']
        assert str(z['folder'])==spec['folder']
    v=[];patch=[]
    with av.open(str(next(src.rglob('first_person_camera_rgb.mp4')))) as video:
        st=video.streams.video[0]
        st.thread_count=1
        for t,f in enumerate(video.decode(video=0)):
            if t>=spec['frames']:break
            if t%4==0:
                rgb=f.to_ndarray(format='rgb24')
                assert np.array_equal(im[t//4],view(rgb))
                v.append(visual(rgb))
                patch.append(region(rgb))
    assert len(v)==len(im)
    v=np.stack(v)
    original=(v@g.prototypes.T).max(1)
    extra=(v@g.bank.T).max(1)
    out=[]
    for a,b,thumb in zip(original,extra,patch):
        _,normal=g.check(float(a),thumb)
        g.recent.append(max(float(a),float(b)))
        more=bool(len(g.recent)==36 and min(g.recent)>.74 and np.mean(g.recent)>.81 and g.quiet>=16 and g.repeat==0 and g.settled_now())
        if more:g.enabled=True
        out.append([a,b,g.delta,g.quiet,g.repeat,g.settled_now(),normal,more,g.enabled])
    arr=np.asarray(out)
    assert arr.shape==(len(im),9)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,audit=arr,folder=spec['folder'])
    tmp.replace(path)
    return True

def main():
    (D/'replay').mkdir(exist_ok=True)
    panel=read(D/'panel.json')
    if sys.argv[1:]==['--check']:
        for k in [0,len(panel)-1]:
            print(k,extract((k,panel[k])))
        return
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    with ProcessPoolExecutor(6) as pool:
        for i,ok in enumerate(pool.map(extract,enumerate(panel))):
            assert ok
            if i%30==0:print('Replayed',i,len(panel))
    print('PASS',len(panel))
if __name__=='__main__':main()

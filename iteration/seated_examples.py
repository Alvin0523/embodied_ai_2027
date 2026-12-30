"""Cache uncompressed-size decoded training and validation RGB at release. No test records."""
from finish_data import F,CAMS,record,Path,pq,cv2,np,av
import sys,os
D=F/'seated'
def example(name):
    with np.load(name) as z:
        ep=int(z['episode']);j=int(np.flatnonzero(z['ix']==z['r'])[0]);dev=bool(z['dev'])
        t=int(z['ix'][j]+4*min(18,max(8,(z['u']-z['r'])//4-3)))
        j=int(np.flatnonzero(z['ix']==t)[0]);h=int(np.flatnonzero(z['ix']==z['u'])[0])
        target=z['y'][h,0];grip_q=z['raw'][h]
        q=z['raw'][j];cmd=z['prev'][j]
    p=D/name.name
    if p.exists():return
    r=record(ep);assert r['split']==('dev' if dev else 'train')
    mp4=next((Path(r['path'])/'videos'/('observation.images.'+CAMS[0])).rglob('*.mp4'))
    with av.open(str(mp4)) as v:
        s=v.streams.video[0];s.thread_count=1
        v.seek(int(t/(30*s.time_base)),stream=s,backward=True)
        for frame in v.decode(video=0):
            i=round(float(frame.pts*s.time_base)*30)
            if i==t:
                pic=frame.to_ndarray(format='rgb24')
                break
        else:raise ValueError(mp4)
    tmp=p.with_suffix('.pending.npz')
    np.savez(tmp,im=cv2.resize(pic,(640,480),interpolation=cv2.INTER_AREA),raw=q,cmd=cmd,target=target,grip_q=grip_q,dev=dev,ep=ep)
    tmp.replace(p)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    D.mkdir(exist_ok=True);cv2.setNumThreads(1)
    paths=list(sorted((F/'cache').glob('[0-9][0-9][0-9].npz')))
    np.random.default_rng(41).shuffle(paths)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,_ in enumerate(pool.map(example,paths)):
            if j%100==0:print(j,flush=True)

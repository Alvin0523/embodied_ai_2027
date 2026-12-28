"""Frame-aligned visual training windows. Supervision comes from demonstrations only."""
from pathlib import Path
import json,sys,os
import numpy as np
import cv2, av, pyarrow.parquet as pq
ROOT=Path('out/grounded')
META=Path('out/galbot-live/validated')
CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
def record(i):return json.loads((META/f'{i:03}.json').read_text())
def ids(split):
    return [i for i in range(900) if record(i)['split']==split]
def velocity(a):
    return a[:,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],np.float32)/4
def load(i):
    item=record(i)
    assert item['split'] in ('train','dev') and item['fps']==30
    root=Path(item['path'])
    t=pq.read_table(next((root/'data').rglob('*.parquet')),columns=['action','observation.state'])
    a,s=[np.stack(t.column(k).to_numpy()).astype('f') for k in (0,1)]
    return root,a,s
def mark(a):
    edges=np.flatnonzero(np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2)
    g,r=next((s,e) for s,e in edges if e-s>=30)
    if g<120:raise ValueError('early close')
    # Heuristic lid lift proxy from the higher wrist before the first sustained close.
    z=np.maximum(a[:g,2],a[:g,9])
    peak=int(np.argmax(z))
    if peak<60 or z[peak]<1.26:raise ValueError('no clear lift proxy')
    start=max(0,peak-100)
    near=np.flatnonzero(z[:peak] < z[peak]-.16)
    if len(near):start=max(0,min(peak-15,int(near[-1])))
    return start,peak,int(g),int(r)
def labels(a,ix):
    start,peak,g,r=mark(a)
    phase=np.searchsorted([start,peak,g,r],ix,side='right')
    v=velocity(a)
    yaw=np.r_[0,np.cumsum(v[:-1,2])*.02]
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.stack([c,-s,s,c],1).reshape(-1,2,2)
    pos=np.vstack((np.zeros((1,2)),np.cumsum((rot@v[:,:2,None])[:,:,0]*.02,0)[:-1]))
    # Future wrist targets transformed into the current base frame, including base displacement.
    end=np.minimum(ix+35,len(a)-1)
    future=a[end][:,[0,1,2,7,8,9]].reshape(-1,2,3).copy()
    world=future[:,:,:2]@rot[end].transpose(0,2,1)+pos[end,None]
    future[:,:,:2]=(world-pos[ix,None])@rot[ix]
    return phase,future.reshape(-1,6)
def prep(i):
    out=ROOT/'views'/f'{i:03}.npz'
    if out.exists():return
    root,a,s=load(i)
    start,peak,g,r=mark(a)
    stop=min(len(a)-16,r+45,2000)
    ix=np.unique(np.r_[np.arange(0,stop,8),np.arange(max(0,g-45),min(stop,g+45),3),np.arange(max(0,start-35),min(peak+30,stop),4)])
    phase,goal=labels(a,ix)
    images=[]
    for name in CAMS:
        path=next((root/'videos'/('observation.images.'+name)).rglob('*.mp4'))
        with av.open(str(path)) as v:
            st=v.streams.video[0];st.thread_count=2
            frames=[]
            for t,f in enumerate(v.decode(video=0)):
                if t==ix[len(frames)]:
                    assert abs(float(f.pts*st.time_base)*30-t)<.1
                    frames.append(cv2.resize(f.to_ndarray(format='rgb24'),(96,72),interpolation=cv2.INTER_AREA))
                    if len(frames)==len(ix):break
            assert len(frames)==len(ix)
            images.append(np.stack(frames))
    tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,images=np.stack(images,1),state=s[ix],phase=phase,goal=goal,y=a[ix[:,None]+np.arange(16)],ix=ix,bounds=[start,peak,g,r])
    tmp.replace(out)
    print('Prepared',i,len(ix),start,peak,g,r,flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    order=ids('dev')[:12]+ids('train')[:192]
    for i in order[int(sys.argv[1])::int(sys.argv[2])]:
        try:prep(i)
        except Exception as e:print('Excluded',i,type(e).__name__,str(e)[:140],flush=True)

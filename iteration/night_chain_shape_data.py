"""Build camera-only tray crops on existing nonsealed demonstrations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from night_chain_angle_policy import (OtherTray,rotated,locate,screen,rectify,
                                       camera,pixels,desk)
from night_chain import save,read
from ground_data import record,CAMS

ROOT=Path('out/recheck/night-chain-shape')
F=Path('out/finish')
A=OtherTray()

def register(rgb,q):
    """Independent of any score or scene. Use the frozen tray registration rule."""
    c=camera(q)
    top=rectify(rgb,c)
    r=locate(top)
    fallback=r is None or r[3] is None or r[2]<2.
    if fallback:r=rotated(top)
    if r is None:return None
    center=screen(r[0]);a=A.locate(top)
    support=a[1] if a is not None else 0.
    error=np.linalg.norm(center-screen(a[0])) if a is not None else 999.
    if fallback and not (support>.37 and error<15):return None
    edge,conf=desk(top,center,r[1])
    h=np.arange(-72,73,dtype='f')/350.
    u=np.array([np.cos(r[1]),np.sin(r[1])])
    v=np.array([-u[1],u[0]])
    xy=r[0]-h[:,None,None]*u-h[None,:,None]*v
    mp=pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.81)],axis=2))
    im=cv2.remap(rgb,mp.astype('f'),None,cv2.INTER_LINEAR)
    if np.mean(im[16:-16,16:-16].sum(2)==0)>.03:return None
    return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),np.r_[r[0],r[1],r[2],support,error,conf,np.linalg.norm(edge-center),int(fallback)]

def sample(f):
    z=np.load(f)
    ep=int(z['ep'])
    assert ep==int(f.stem)
    rgb=z['im'];q=z['raw'];dev=bool(z['dev'])
    assert record(ep)['split']==('dev' if dev else 'train')
    return ep,dev,f.parent.name,register(rgb,q)

def empty(f):
    """Empty box candidates before the first sustained close, plus reset frames."""
    import av
    from ground_data import load
    z=np.load(f);ep=int(z['episode']);dev=bool(z['dev'])
    r=record(ep)
    assert r['split']==('dev' if dev else 'train')
    d,a,q=load(ep)
    g=int(z['g'])
    assert g>40 and (a[g:g+24,15]<0).all()
    mp4=next((d/'videos'/('observation.images.'+CAMS[0])).rglob('*.mp4'))
    items=[]
    with av.open(str(mp4)) as v:
        st=v.streams.video[0];st.thread_count=1
        for t,kind in [(0,'start'),(g-16,'empty')]:
            v.seek(int(t/(30*st.time_base)),stream=st,backward=True)
            for frame in v.decode(video=0):
                j=round(float(frame.pts*st.time_base)*30)
                if j!=t:continue
                rgb=cv2.resize(frame.to_ndarray(format='rgb24'),(640,480),interpolation=cv2.INTER_AREA)
                items.append((ep,dev,kind,register(rgb,q[t])))
                break
    assert len(items)==2
    return items

def pack(rows,name):
    cropped=[(ep,dev,kind,p,img) for ep,dev,kind,a in rows if a is not None for img,p in [a]]
    counts={}
    for kind in sorted({r[2] for r in rows}):
        counts[kind]=[sum(k==kind for _,_,k,x in rows),sum(k==kind and x is not None for _,_,k,x in rows)]
    print(name,counts,flush=True)
    save(ROOT/(name+'-coverage.json'),counts)
    if not cropped:return
    ep,dev,kind,vis,img=map(np.array,zip(*cropped))
    np.savez(ROOT/(name+'.npz'),ep=ep,dev=dev,kind=kind,vis=vis,img=img)

def main():
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        if not (ROOT/'expert.npz').exists():
            files=[f for d in ['rim','seated'] for f in sorted((F/d).glob('???.npz'))]
            rows=list(pool.map(sample,files))
            pack(rows,'expert')
        files=sorted((F/'cache').glob('???.npz'))
        selected=[f for i,f in enumerate(files) if i%5==0 or record(int(f.stem))['split']=='dev']
        items=[]
        for i,x in enumerate(pool.map(empty,selected)):
            items.extend(x)
            if i%50==0:print('empty/start records',i,flush=True)
        pack(items,'empty')

if __name__=='__main__':main()

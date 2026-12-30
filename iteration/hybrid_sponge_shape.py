"""Radial alignment with a measured disc and two independent tray references."""
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
D=Path('out/recheck/hybrid-sponge')
R=53
K=61
Y,X=np.mgrid[-K:K+1,-K:K+1].astype('f')
norm=np.maximum(1,np.hypot(X,Y))
rad=np.exp(-.5*((norm-R)/1.9)**2)
rad=rad/rad.sum()/norm**2
weights=(rad*X*X,rad*Y*Y,2*rad*X*Y)
A=np.arange(240)*np.pi/120
T=np.stack([np.cos(A),np.sin(A)],axis=-1)
grid=T[:,None,:]*np.arange(47,60)[None,:,None]
scale=np.array([350.,-350.])

def analyze(row,im):
    main,fixed,near=row[:6].reshape(3,2)
    if not np.isfinite(near).all():return
    ref=(fixed+near)*.5
    anchor=(ref-main)*scale+88
    gap=np.linalg.norm(fixed-near)*1000
    blurred=cv2.GaussianBlur(im.astype('f'),(5,5),1.1)
    gx=cv2.Sobel(blurred,-1,1,0,scale=.125)
    gy=cv2.Sobel(blurred,-1,0,1,scale=.125)
    d=np.maximum(2.,np.hypot(gx,gy))**2
    score=sum(cv2.matchTemplate(a,k,cv2.TM_CCORR)for a,k in zip((gx*gx/d,gy*gy/d,gx*gy/d),weights))
    y,x=np.mgrid[K:177-K,K:177-K]
    dist=np.hypot(x-anchor[0],y-anchor[1])
    peak=np.unravel_index(np.argmax(score-.00005*dist**2),score.shape)
    center=np.array([x[peak],y[peak]])
    u,v=center
    edges=np.hypot(gx,gy)
    cvmap=(grid+center).astype('f')
    r=lambda im: cv2.remap(im,cvmap,None,cv2.INTER_LINEAR)
    gradient=np.abs(r(gx)*T[:,0:1]+r(gy)*T[:,1:2])
    strength=gradient/np.maximum(r(edges),1.)
    angular=(strength>.9)&(gradient>2.)
    support=np.any(angular[:,3:-3],axis=1)
    gap_arc=support.reshape(12,-1).mean(1)
    # Include gradients outside the handle, in case a bright reflection hides it.
    y,x=np.mgrid[-15:16,-20:21]
    roi=im[v-15:v+16,u-20:u+21]
    centered=(x*x+y*y)<15**2
    detail=np.mean(np.abs(roi.astype('f')-blurred[v-15:v+16,u-20:u+21])[centered])
    return np.r_[center-anchor,score[peak],support.mean(),np.mean(gap_arc>.5),np.percentile(gap_arc,25),gap,
                 row[8],row[10],detail,np.mean(roi[centered]<110),np.std(roi[centered]),main+(center-88)/scale]
def one(path):
    items=[]
    with np.load(path)as data:
        for i,im in zip(data['states'],data['images']):
            vals=analyze(i,im)
            if vals is not None:items.append([*i[14:],*vals])
    return path.stem,np.asarray(items)
if __name__=='__main__':
    cv2.setNumThreads(1)
    archive=json.loads((D.parent/'night-chain-angle/release-list.json').read_text())
    add=json.loads((D.parent/'night-chain-shape/independent.json').read_text())
    with ThreadPoolExecutor(max_workers=3)as pool:
        examples=dict(pool.map(one,sorted((D/'box').glob('*.npz'))))
    np.savez(D/'profile.npz',**examples)
    for i,r in enumerate(archive+add):
        rec=examples.get(f'{i:03}')
        if rec is None or not len(rec):continue
        y=rec[(rec[:,0]>92)&(rec[:,0]<=192)]
        if len(y)<5:continue
        m=np.median(y,axis=0)
        print(i,'P' if r['pack']else '-',np.round(m[2:-2],2),np.round(np.std(y[:,-2:],axis=0)*1000,1))

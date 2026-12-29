import cv2,numpy as np,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path('out/recheck/hybrid-sponge')
Y,X=np.mgrid[-42:43,-42:43].astype('f')
WEIGHT=((X/34)**2+(Y/32)**2)<1
RADIUS=np.arange(48,59,dtype='f')
PHI=np.arange(180)*np.pi/90
Z=np.stack((np.cos(PHI),np.sin(PHI)),axis=-1)[:,None,:].astype('f')
RING=Z*RADIUS[None,:,None]
SCALE=np.array([350.,-350.])
def locate(row,im):
    main,fixed,near=row[:6].reshape(3,2)
    if not np.isfinite(near).all()or row[10]<.32:return
    ref=(fixed+near)*.5
    anchor=(ref-main)*SCALE+88
    if np.min(anchor)<44 or np.max(anchor)>132:return
    crop=cv2.getRectSubPix(im,(85,85),tuple(anchor.astype(float)))
    dark=np.maximum(0.,155.-crop.astype('f'))*WEIGHT
    support=dark.sum()
    if support<400.:return
    offset=np.array([(dark*g).sum()/support for g in (X,Y)])
    c=np.stack([X.ravel(),Y.ravel()],axis=0)
    cvar=(c*dark.ravel())@c.T/support-np.outer(offset,offset)
    eig=np.sqrt(np.linalg.eigvalsh(cvar).clip(min=0))
    e=np.linalg.norm(fixed-near)*1000
    valid=WEIGHT & (crop<145)
    return np.r_[*offset,*eig,support/145,np.mean(valid),np.linalg.norm(offset),e,row[8],row[10],*ref,*(ref+offset/SCALE)]
def run(path):
    with np.load(path)as z:
        n=z['states']
        records=[]
        for row,image in zip(n,z['images']):
            v=locate(row,image)
            if v is not None:records.append(np.r_[row[14:],v])
    return path.stem,np.asarray(records)
if __name__=='__main__':
    cv2.setNumThreads(1)
    archive=json.loads((D.parent/'night-chain-angle/release-list.json').read_text())+json.loads((D.parent/'night-chain-shape/independent.json').read_text())
    rows=dict(run(path)for path in sorted((D/'box').glob('*.npz')))
    np.savez(D/'textured.npz',**rows)
    train=run(D/'TRAIN-box.npz')[1]
    print(len(train),np.percentile(train[:,8:16],[10,50,90],axis=0).round(2))
    for key,v in rows.items():
        if len(v)<14:continue
        p=v[v[:,0]>90]
        if len(p)<8:continue
        a=p[:,3:5];median=np.median(p,axis=0)
        print(key+' '+('P'if archive[int(key)]['pack']else '-')+' %d |%.1f %.1f %.1f %.1f %.1f %.1f %.1f'%(len(p),*median[[3,4,5,6,7,9,2]]),round(np.linalg.norm(np.std(p[:,-2:],axis=0))*1000,1))

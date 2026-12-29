"""Visual seat check from public observations. Training supervision is approximate."""
from tray_geometry import *
from collections import deque
F=Path('out/finish')
def crop(rgb,q,rotated_hint=False):
    c=camera(q)
    result=locate(rectify(rgb,c),rotated_hint=rotated_hint)
    if result is None or result[2]<2. or result[3] is None:return None
    pos,angle,conf,hint,left=result
    # Project the part plane into a table-aligned crop around the empty box.
    h=np.arange(-63,64,dtype='f')/350.
    u=np.array([np.cos(angle),np.sin(angle)])
    v=np.array([-u[1],u[0]])
    xy=pos-h[:,None,None]*u-h[None,:,None]*v
    maps=pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.83)],axis=2))
    patch=cv2.remap(rgb,maps.astype('f'),None,cv2.INTER_LINEAR)
    if np.mean(patch[20:-20,20:-20].sum(2)==0)>.08:return None
    return patch,pos,angle
def features(patch):
    a=patch.mean(2).astype('f')
    if not a.size:return None
    a[a==0]=225
    a=cv2.GaussianBlur(a,(5,5),1.3)
    dark=np.clip((194.-a)/100.,0,1)
    edge=np.minimum(1.,np.abs(a-cv2.GaussianBlur(a,(19,19),5))/16.)
    x=np.dstack((dark,edge))
    return cv2.resize(x,(12,12),interpolation=cv2.INTER_AREA).ravel()
def example(fn):
    with np.load(fn) as z:
        c=crop(z['im'],z['raw'])
        if c is None:return
        a,pos,ang=c
        return a,bool(z['dev']),int(z['ep']),fn.parent.name=='seated'
def fit():
    import concurrent.futures as cf
    cv2.setNumThreads(1)
    paths=[f for folder in ['seated','rim'] for f in sorted((F/folder).glob('???.npz'))]
    with cf.ThreadPoolExecutor(3) as pool:
        rows=[r for r in pool.map(example,paths) if r is not None]
    print('patches',len(rows),flush=True)
    patch,dev,ep,y=map(np.array,zip(*rows))
    np.savez(F/'disc-patches.npz',patch=patch,dev=dev,ep=ep,y=y)
    x=np.array([features(a) for a in patch])
    p=np.c_[x,np.ones(len(x))]
    xt=p[~dev]
    w=np.linalg.solve(xt.T@xt+3*np.eye(p.shape[1]),xt.T@y[~dev])
    for label in (False,True):
        val=dev&(y==label)
        print('held out',label,val.sum(),np.percentile(p[val]@w,[5,25,50,75,95]).round(2))
    np.save(F/'seated-w.npy',w)
if __name__=='__main__':fit()

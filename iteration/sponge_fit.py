"""Learn the approach to the sponge from training-only next-grasp commands."""
from tray_geometry import *
F=Path('out/finish')
def marker_rim(im):
    b=locate(im)
    line=border(im)
    if b is None or b[3] is None or b[2]<2 or line is None:return None
    o,u,v=line
    x=b[3]-49
    xy=o+(x+np.arange(-33,34))[None,:,None]*u+np.arange(96)[:,None,None]*v
    rect=cv2.remap(im,xy.astype('f'),None,cv2.INTER_LINEAR)
    r,g,bl=rect.astype('f').transpose(2,0,1)
    mask=((g>r+11)&(g>=bl-7)&(g>140)&(r>115)).astype('uint8')
    n,l,stat,cent=cv2.connectedComponentsWithStats(mask)
    ok=[(area,i) for i,((a,y,w,h,area),(cx,cy)) in enumerate(zip(stat,cent)) if i>0 and 7<w<34 and 15<h<50 and 130<area<850 and 8<cy<70 and abs(cx-33)<3]
    if not ok:return None
    _,i=max(ok);dx,dy=cent[i]
    p=world(o+u*(x+dx-33)+v*dy)
    if not .16<np.linalg.norm(p-b[0])<.43:return None
    a=np.argwhere(l==i);e=np.linalg.eigh(np.cov(a.T))[1][:,-1]
    return p,b[1],np.arctan(e[1]/e[0])
def one(f):
    with np.load(f) as z:
        v=marker_rim(rectify(z['im'],camera(z['raw'])))
        if v is None:return None
        xy,theta,alpha=v
        w=transform(z['grip_q'],arms[1])
        return np.r_[xy,theta,alpha],z['target'],w,z['dev']
def train():
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        data=[r for r in pool.map(one,sorted((F/'seated').glob('???.npz'))) if r is not None]
    x,target,w,dev=map(np.stack,zip(*data))
    np.savez(F/'sponge-data.npz',x=x,target=target,w=w,dev=dev)
def fit():
    d=np.load(F/'sponge-data.npz')
    x,w,dev,target=(d[k] for k in ['x','w','dev','target'])
    ori=Rot.from_quat(target[:,10:14]).as_matrix()
    label=np.c_[target[:,7:10],ori[:,:2].reshape(-1,6)]
    print('train,dev',len(x)-sum(dev),sum(dev),'input',np.percentile(x[~dev],[10,50,90],axis=0).round(2),'wrist',np.percentile(label[~dev,:3],[10,50,90],axis=0).round(3))
    X=np.c_[x,np.ones(len(x))]
    mask=~dev
    for _ in range(5):
        W=np.linalg.solve(X[mask].T@X[mask]+np.eye(X.shape[1])*.03,X[mask].T@label[mask])
        dist=np.linalg.norm((X@W-label)[:,:3],axis=1)
        mask=(~dev)&(dist<.118)
    print('fit',sum(mask),'dev position residual',np.percentile(dist[dev],[10,50,90]).round(3),'fixed',np.median(np.linalg.norm(label[dev,:3]-np.median(label[mask,:3],axis=0),axis=1)).round(3))
    print('coef',W[:,:3].round(3))
    np.savez(F/'sponge-fit.npz',coef=W,lo=np.percentile(label[mask,:3],5,axis=0),hi=np.percentile(label[mask,:3],95,axis=0),center=np.median(x[mask],axis=0),spread=np.percentile(x[mask],80,axis=0)-np.percentile(x[mask],20,axis=0))
if __name__=='__main__':train();fit()

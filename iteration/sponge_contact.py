"""Fit contact geometry at the next actual sustained close, correcting for the moving base."""
from sponge_fit import F,marker_rim,one,np,Rot,cv2
from concurrent.futures import ThreadPoolExecutor
def train():
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        data=[r for r in pool.map(one,sorted((F/'sponge-grip').glob('???.npz'))) if r is not None]
    print('visible contacts',len(data))
    if data:
        x,a,w,d=map(np.stack,zip(*data))
        np.savez(F/'sponge-contacts.npz',x=x,a=a,w=w,d=d)
def fit():
    z=np.load(F/'sponge-contacts.npz');x,a,w,d=map(z.get,['x','a','w','d'])
    p=w[:,:3,3];r=w[:,:3,:3]
    close=Rot.from_quat(a[:,10:14]).as_matrix()
    yaw=-x[:,2]-x[:,3]
    ref=Rot.from_euler('z',-yaw[:,None]).as_matrix()
    local=ref@r
    def quant(v):return np.percentile(v,[10,50,90],axis=0).round(3)
    X=np.concatenate([r,np.broadcast_to(np.array([0.,0.,-1.])[None,:,None],(len(r),3,1))],axis=2)
    Y=np.c_[x[:,:2],np.zeros(len(r))]-p
    keep=~d
    if not keep.sum():return
    print('sensor',quant(x[keep]),'wrist',quant(p[keep]),'aligned pinch',quant(local[keep,:,1]),'offset',quant(Y[keep]))
    for _ in range(4):
        v=np.linalg.lstsq(X[keep].reshape(-1,4),Y[keep].reshape(-1),rcond=None)[0]
        err=np.linalg.norm(X@v-Y,axis=1)
        keep=(~d)&(err<.074)
        if not keep.any():return
    print('fit',v.round(3),'inliers',keep.sum(),'train',quant(err[keep]),'dev',sum(d),quant(err[d]) if d.any() else None)
    print('cmd bias',quant(a[keep,7:10]-p[keep]))
    print('rot',np.median(local[keep],axis=0).round(3))
    if keep.sum()<20:return
    orientation=Rot.from_matrix((ref@close)[keep]).mean().as_matrix()
    np.savez(F/'sponge-contact.npz',offset=v[:3],z=v[3],orientation=orientation,med=np.median(p[keep],axis=0),bias=np.median(a[keep,7:10]-p[keep],axis=0),lo=np.percentile(p[keep],10,axis=0),hi=np.percentile(p[keep],90,axis=0))
if __name__=='__main__':train();fit()

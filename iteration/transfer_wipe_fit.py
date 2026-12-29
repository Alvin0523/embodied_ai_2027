"""Learn base displacement from sponge-grasp pose to the first sustained working pose."""
from ground_data import *
from concurrent.futures import ThreadPoolExecutor
W=Path('out/wipe')
def travel(a):
    v=velocity(a)
    yaw=np.r_[0,np.cumsum(v[:,2])/50]
    s,c=np.sin(yaw[:-1]),np.cos(yaw[:-1])
    xy=np.stack([v[:,0]*c-v[:,1]*s,v[:,0]*s+v[:,1]*c],1)
    return np.c_[np.vstack([np.zeros(2),np.cumsum(xy,0)/50]),yaw]
def sample(p):
    with np.load(p) as z:u,v,ep,dev=int(z['u']),int(z['v']),int(z['episode']),bool(z['dev'])
    if v-u<350:return
    _,a,raw=load(ep)
    a=a[u:min(v,u+560)]
    pos=travel(a)[:-1];motion=velocity(a)
    low=np.where((np.arange(len(a))>=140)&(a[:,9]<1.265)&(pos[:,1]>.28)&(np.linalg.norm(motion,axis=1)<.15))[0]
    if len(low)<12:return
    j=int(low[0]);k=low[:24]
    target=np.median(pos[k],axis=0)
    if not (.28<target[1]<1.25 and abs(target[0])<.65 and abs(target[2])<.7):return
    return ep,dev,a[0,7:10],target,j,np.median(a[k,7:10],axis=0),pos[:j],motion[:j]
def fit():
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        rows=[v for v in pool.map(sample,sorted(Path('out/finish/cache').glob('???.npz'))) if v]
    ep,dev,x,y,t,arm=(np.asarray([r[i] for r in rows]) for i in range(6))
    print(len(rows),sum(dev),'median target and time',np.median(y[~dev],0),np.median(t[~dev]),'work pose',np.median(arm[~dev],0))
    assert len(rows)>180 and dev.sum()>8
    x0=np.median(x[~dev],0);y0=np.median(y[~dev],0)
    X=x[~dev]-x0;Y=y[~dev]-y0
    coef=np.linalg.solve(X.T@X+.08*np.eye(3),X.T@Y)
    lo,hi=np.percentile(y[~dev],[5,95],axis=0)
    guess=np.clip((x-x0)@coef+y0,lo,hi)
    err=lambda p:np.percentile(np.linalg.norm((p-y)[dev,:2],axis=1),[50,90])
    print('median reference,regression',err(y0),err(guess),'coefficients',coef)
    use=bool(err(guess)[0]<err(y0)[0] and err(guess)[1]<=1.12*err(y0)[1])
    dif=np.concatenate([r[3]-r[6] for r in rows if not r[1]])
    speed=np.concatenate([r[7] for r in rows if not r[1]])
    gain=np.sum(dif*speed,axis=0)/(dif**2).sum(0)
    vmax=np.percentile(np.abs(speed),98,axis=0)
    print('gain,cap,use',gain,vmax,use)
    pose=np.median(arm[~dev],axis=0)
    arm_limits=np.percentile(arm[~dev],[10,90],axis=0)
    np.savez(W/'transfer-v2.npz',pose=pose,arm_limits=arm_limits,x0=x0,y0=y0,coef=coef,lo=lo,hi=hi,use=use,gain=gain,vmax=vmax,train=(~dev).sum(),dev=dev.sum(),errors=np.stack([err(y0),err(guess)]))
if __name__=='__main__':fit()

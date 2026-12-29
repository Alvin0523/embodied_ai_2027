"""Estimate sponge orientation from the same wrist crop used to authorize a close."""
import numpy as np,cv2
from pathlib import Path
F=Path('out/finish')
def axis(rgb):
    image=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA).astype('f')
    r,g,b=image.transpose(2,0,1)
    mask=((g>r+12)&(g>b-10)&(b>r+7)&(g>100)).astype('uint8')
    n,l,stats,centers=cv2.connectedComponentsWithStats(mask)
    obs=[(a,i) for i,(x,y,w,h,a) in enumerate(stats) if i and a>28 and 5<w<64 and 6<h<70]
    if not obs:return
    a,i=max(obs)
    m,e=np.linalg.eigh(np.cov(np.argwhere(l==i).T))
    if m[1]<m[0]*1.5:return
    return float((np.arctan2(e[1,-1],e[0,-1])+np.pi/2)%np.pi-np.pi/2),a
def inspect():
    import torch,json
    cv2.setNumThreads(1)
    d=torch.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    frames=torch.where((d['until']==0)&~d['dev'])[0]
    seen=[x for j in frames if (x:=axis(d['im'][j,1].numpy()))]
    phi=np.asarray(seen)[:,0]
    med=.5*np.arctan2(np.median(np.sin(2*phi)),np.median(np.cos(2*phi)))
    cutoff=np.percentile(abs((phi-med+np.pi/2)%np.pi-np.pi/2),90)
    print(len(frames),len(seen),np.degrees([med,cutoff]),np.percentile(np.degrees(phi),[10,25,50,75,90]))
    for p in sorted((F/'assisted').glob('a*/summary.json')):
        r=json.load(open(p));t=r.get('next_grip')
        if not t or not (p.parent/'approach-sponge.npy').exists():continue
        cap=cv2.VideoCapture(str(next(p.parent.rglob('right_hand_camera_rgb.mp4'))))
        cap.set(1,t-16)
        items=[]
        for i in range(17):
            ok,b=cap.read()
            if i%4==0 and ok:
                item=axis(b[:,:,::-1])
                items.append([round(np.degrees(item[0])),item[1]] if item else [])
        cap.release()
        print(p.parent.name,r.get('sponge_evidence'),items)
    np.savez(F/'wrist-angles.npz',median=med,p90=cutoff,count=len(phi))
if __name__=='__main__':inspect()
def angle(r):
    return np.arctan2(-r[0,1],r[1,1])
def wrap(value):
    return (value+np.pi/2)%np.pi-np.pi/2
def train():
    import torch
    cv2.setNumThreads(1)
    d=torch.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    y=d['target'].numpy();x=d['x'].numpy();ep=d['episode'].numpy();t=d['until'].numpy()
    with np.load(F/'wrist-angles.npz') as f:mu=float(f['median'])
    items=[]
    for e in np.flatnonzero(t==0):
        target=angle(y[e,0,12:18].reshape(2,3))
        for j in range(max(0,e-12),e+1):
            if ep[j]!=ep[e] or t[j]!=4*(e-j):continue
            item=axis(d['im'][j,1].numpy())
            if not item or item[1]<150:continue
            a=wrap(item[0]-mu)
            if abs(a)>1.2:continue
            delta=wrap(target+y[j:e,:4,20].sum()/50-angle(x[j,12:18].reshape(2,3)))
            items.append([ep[j],t[j],bool(d['dev'][j]),a,delta])
    ep,t,dev,a,y=np.asarray(items).T
    assert not set(ep[dev==1])&set(ep[dev==0])
    print('episodes',len(set(ep[dev==0])),len(set(ep[dev==1])))
    reports=[]
    for seed in [1911,1912]:
        train=np.unique(ep[dev==0])
        subset=np.random.default_rng(seed).choice(train,int(.9*len(train)),replace=False)
        keep=np.isin(ep,subset)
        weights=keep.astype(float)
        for _ in range(6):
            gain=np.dot(a*weights,y)/np.dot(a*weights,a)
            weights=keep*np.minimum(1,.14/(abs(wrap(y-gain*a))+1.e-5))
        print('gain',gain)
        for mask in [(dev==1),(dev==1)&(abs(a)>.275),(dev==1)&(t>0)&(t<=24)]:
            old,new=[np.degrees(abs(wrap(y[m]-f*a[m]))) for f,m in [(0,mask),(gain,mask)]]
            print('median',mask.sum(),np.median(old),np.median(new),'p90',np.percentile(old,90),np.percentile(new,90))
            reports.append([seed,gain,mask.sum(),np.median(old),np.median(new),np.percentile(old,90),np.percentile(new,90)])
    np.save(F/'wrist-angle-gains.npy',reports)
class WristCorrection:
    def __init__(self,seed):
        assert seed in (1911,1912)
        with np.load(F/'wrist-angles.npz') as f:
            self.mean=float(f['median']);self.tol=float(f['p90'])
        fit=np.load(F/'wrist-angle-gains.npy')
        self.gain=float(fit[fit[:,0]==seed,1][0])
        assert 0<self.gain<.25
        self.log=[]
    def update(self,t,rgb,w,pose,yaw):
        item=axis(rgb)
        if not item or item[1]<150:return yaw,False
        err=wrap(item[0]-self.mean)
        block=abs(err)>self.tol
        if block:
            yaw=float(angle(w)-angle(pose)+np.clip(self.gain*err,-.09,.09))
        self.log.append([t,item[0],item[1],err,yaw,int(block)])
        return yaw,not block

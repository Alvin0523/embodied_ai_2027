"""Calibrate motion limits, wrist orientation and visual grasp evidence from demonstrations."""
from sponge_contact import F,np,Rot,cv2
def green(rgb):
    im=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA).astype('f')
    r,g,b=im.transpose(2,0,1)
    mask=((g>r+12)&(g>b-10)&(b>r+7)&(g>100)).astype('uint8')
    n,l,stats,centers=cv2.connectedComponentsWithStats(mask)
    cand=[(area,x,y) for (u,v,w,h,area),(x,y) in zip(stats[1:],centers[1:]) if area>28 and 5<w<64 and 6<h<70]
    if cand:
        a,x,y=max(cand)
        return np.array([x,y,a])
def fit():
    import torch
    d=torch.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    near=(d['until']==0)&~d['dev']
    js=torch.where(near)[0]
    pre=js-10;post=js+14
    good=(post<len(d['x']))&(d['episode'][pre]==d['episode'][js])
    js=js[good];js=js[d['episode'][js+14]==d['episode'][js]]
    tip=d['x'][js,21:24]
    up=d['x'][js+14,21:24]-tip
    views=[green(a) for a in d['im'][js,1].numpy()]
    stats=np.array([v for v in views if v is not None])
    print('post',len(js),'screen',len(stats),'contact',np.percentile(stats,[5,50,95],axis=0).round(2))
    print('up',torch.quantile(up,torch.tensor([.1,.5,.9]),dim=0),'pre-z',torch.quantile(d['x'][js-10,23],torch.tensor([.5,.8])))
    z=np.load(F/'sponge-contacts.npz');x=z['x']
    ref=Rot.from_euler('z',(x[:,2]+x[:,3])[:,None]).as_matrix()
    rot=ref@Rot.from_quat(z['a'][:,10:14]).as_matrix()
    ok=(rot[:,1,1]>.93)&~z['d']
    canonical=Rot.from_matrix(rot[ok]).mean().as_matrix()
    print('aligned',ok.sum(),canonical.round(2))
    np.savez(F/'sponge-motion.npz',lift=torch.median(up,dim=0).values.numpy(),high=torch.quantile(d['x'][js-10,23],.8).item(),aligned=canonical,screen=np.percentile(stats,[5,50,95],axis=0))
if __name__=='__main__':fit()

"""Pack alignment-checked training tensors once. The index is for training only."""
from mv_prepare import D,cv2,np
from aim_data import D as AIM
import torch
def pack():
    cv2.setNumThreads(1)
    a=torch.load(AIM/'data.pt',weights_only=True,map_location='cpu',mmap=True)
    dev,ep,t=(a[k].flatten() for k in ['dev','ep','offset'])
    assert [ep[dev==b].unique().numel() for b in [False,True]]==[802,49]
    assert not torch.isin(ep[dev].unique(),ep[~dev].unique()).any()
    out=torch.empty((len(ep),3,72,72,3),dtype=torch.uint8)
    for j,i in enumerate(ep.unique()):
        rows=torch.where(ep==i)[0]
        with np.load(D/'views'/f'{int(i):03d}.npz') as v:
            assert (v['offset']==t[rows].numpy()).all() and (dev[rows]==bool(v['dev'])).all()
            out[rows,:2]=torch.from_numpy(v['extra'])
        out[rows,2]=torch.from_numpy(np.stack([cv2.resize(m,(72,72),interpolation=cv2.INTER_AREA) for m in a['im'][rows,1].numpy()]))
        if j%100==0:print('aligned',j,flush=True)
    ix=torch.arange(2,len(ep)-4)
    ix=ix[(ep[ix-2]==ep[ix])&(ep[ix+4]==ep[ix])]
    assert ((t[ix]-t[ix-2]==8)&(t[ix+4]-t[ix]==16)).all()
    assert torch.equal(a['prev'][ix+4,7:10],a['a'][ix,15,3:6])
    assert torch.equal(a['im'][ix,0],a['im'][ix-2,1])
    assert ep[ix].unique().numel()==851
    torch.save(dict(im=out,dev=dev,ep=ep,t=t,j=ix,x=a['x'],a=a['a']),D/'data.tmp')
    (D/'data.tmp').replace(D/'data.pt')
    print('PASS',len(ix),len(ix[~dev[ix]]),len(ix[dev[ix]]))
if __name__=='__main__':pack()

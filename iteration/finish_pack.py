from finish_data import F,image,cv2,np
from geometry import torch,encode,base,fk
def state(raw,prev):
    w=fk(raw)[:,0]
    pose=torch.cat((w[:,:,:3,3].flatten(1),w[:,:,:2,:3].flatten(1)),1)
    return torch.cat([pose,encode(prev,None,'absolute6')[:,:18],raw[:,[65,69]]],1)
def compact(img):
    return cv2.resize(img,(64,64),interpolation=cv2.INTER_AREA)
def pack():
    cv2.setNumThreads(1)
    paths=sorted((F/'cache').glob('[0-9][0-9][0-9].npz'))
    skip=list((F/'cache').glob('*.skip'))
    assert len(paths)+len(skip)==851
    parts=[]
    for j,p in enumerate(paths):
        with np.load(p) as z:
            t=z['ix'];n=len(t);ims=z['images']
            im=np.stack([compact(q) for q in ims.reshape(-1,96,96,3)]).reshape(n,2,64,64,3)
            parts.append(dict(im=im,raw=z['raw'],prev=z['prev'],y=z['y'],future=z['future'],ix=t,episode=np.full(n,int(z['episode'])),dev=np.full(n,bool(z['dev'])),after=t-z['r'],until=z['u']-t))
    d={k:torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}
    del parts
    d['x']=state(d.pop('raw'),d.pop('prev'))
    a=d.pop('y')
    d['target']=torch.cat([encode(a,None,'absolute6')[...,:18],base(a),a[...,14:16].sign()],2)
    d['future']=encode(d['future'],None,'absolute6')[:,:6]-d['x'][:,18:24]
    for k in d:
        assert torch.isfinite(d[k]).all(),k
    train=d['episode'][~d['dev']].unique();dev=d['episode'][d['dev']].unique()
    assert not torch.isin(train,dev).any()
    print('Training/development exclusions windows',len(train),len(dev),len(skip),len(d['ix']))
    torch.save(d,F/'data.tmp');(F/'data.tmp').replace(F/'data.pt')
if __name__=='__main__':pack()

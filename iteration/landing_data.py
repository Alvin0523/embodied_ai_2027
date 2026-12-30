"""Align three optical views to unmodified GR00T tokens and demonstration action windows."""
from landing_points import *
from front_data import D,torch
from inside_data import I
from phase_open_fit import subsets

def prepare():
    f=torch.load(D/'cache.pt',map_location='cpu',weights_only=True)
    d=torch.load(I/'cache.pt',map_location='cpu',weights_only=True)
    keep,_=subsets(d)
    z=d['vis'].view(-1,3,4,64)
    d['vis']=torch.cat([z[:,0].flatten(1),z[:,1:].mean(2).flatten(1)],1)
    d['arm']=d['arm'][:,:6]
    early=f['ix']<72
    klist=('episode','dev','ix','arm','body','target','vis')
    pack={k:torch.cat([f[k][early],d[k][keep]]) for k in klist}
    pack['up']=torch.cat([torch.zeros(int(early.sum())),(d['phase'][keep]==1).float()])
    order=(pack['episode']*10000+pack['ix']).argsort()
    pack={k:v[order] for k,v in pack.items()}
    assert (pack['target'][:,:,22]>0).all()
    imgs=[];points=[]
    for e in pack['episode'].unique().tolist():
        sel=pack['episode']==e
        t=pack['ix'][sel].numpy()
        assert t[0]==0 and np.all(np.diff(t)>0)
        with np.load(L/'cache'/f'{e:03}.npz') as x,np.load(L/'marks'/f'{e:03}.npz') as m:
            assert x['dev']==bool(pack['dev'][sel][0]) and np.array_equal(x['ix'],m['ix'])
            j=np.searchsorted(x['ix'],t)
            if j.max()>=len(x['ix']):raise RuntimeError((e,t.max(),x['ix'].max()))
            assert np.array_equal(t,x['ix'][j])
            data=x['images'][j]
            marks=m['marks'][j]
            for im,q in zip(data,marks):
                for c,h in [(1,6),(2,10)]:
                    if q[h+3]:
                        a=int(q[h]*160);b=int(q[h+1]*120)
                        if np.median(im[c,max(0,b-7):b-2,a-5:a+6])<185 or np.median(im[c,b+3:b+8,a-5:a+6])<185:q[h:h+4]=0
            imgs.append(np.stack([np.stack([cv2.resize(u,(80,60),interpolation=cv2.INTER_AREA) for u in im]) for im in data]))
            points.append(marks)
    pack['images']=torch.from_numpy(np.concatenate(imgs))
    pack['points']=torch.from_numpy(np.concatenate(points))
    for dev,n in [(True,49),(False,802)]:
        j=pack['dev']==dev
        assert len(pack['episode'][j].unique())==n
        print('dev',dev,'n',int(j.sum()),'point counts',pack['points'][j][:,[5,9,13]].sum(0),flush=True)
    assert torch.isfinite(pack['points']).all()
    torch.save(pack,L/'combined.tmp');(L/'combined.tmp').replace(L/'combined.pt')
if __name__=='__main__':
    cv2.setNumThreads(1)
    prepare()

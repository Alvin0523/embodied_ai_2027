"""Check that live history exactly matches cached features before queuing the fits."""
from landing_model import torch,Landing,L,point_features
from open_motion import History,config,table,make_net,mask
from pathlib import Path
d=torch.load(L/'combined.pt',map_location='cpu',weights_only=True)
x=torch.cat([d[k] for k in ('vis','arm','body')],1)
pts=point_features(d['points'])[0]
z,contact=table(d,x,pts)
print(len(z),z.shape,int(contact.sum()),int(z[:,-1].sum()))
for i in (torch.where(z[:,-1]>0)[0][::499]).tolist():
    j=int(torch.searchsorted(d['episode']*10000+d['ix'],d['episode'][i]*10000+d['ix'][i]-12))
    h=History()
    for _ in range(3):h.update(x[j:j+1],pts[j:j+1],torch.zeros(0,20))
    a=torch.zeros(12,20);a[-1,[0,1,2,7,8,9]]=d['target'][j,11,:6]
    live=h.update(x[i:i+1],pts[i:i+1],a)
    torch.testing.assert_close(live,z[i:i+1])
for feedback in (True,False):
    y=make_net(Landing)(d['images'][:4].float()/127.5-1,mask(z[:4].clone(),feedback),pts[:4])[0]
    assert y.shape==(4,4,24) and torch.isfinite(y).all()
print('train and live history agree')

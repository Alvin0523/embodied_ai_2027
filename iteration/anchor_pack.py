"""Prepare matched whole-task windows. Pinned to the manifest. No test reads."""
from live_model import OLD,ROOT,torchload,windows
from ground_data import load,record
import torch,numpy as np
from pathlib import Path
import csv,hashlib,sys
R=Path("out/anchor-check")
def packset(split):
 items=[r for r in csv.DictReader((R/'manifest.csv').open()) if r['pool']==split]
 assert len(items)=={'pilot96':96,'dev':49}[split]
 data=[]
 for r in items:
    i=int(r['episode'])
    assert record(i)['split']==('dev' if split=='dev' else 'train')
    _,a,s=load(i)
    assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
    f=OLD/'features' if i<56 else ROOT/'features'
    obj=torchload(f/f'{i:02}.pt')
    t=np.array(windows(a))
    y=obj['y'].float()
    assert torch.allclose(y,torch.tensor(a[t[:,None]+np.arange(16)]),atol=1e-6)
    origin=obj['origin'].float()
    prev=torch.tensor(a[np.maximum(t-1,0)][:,[0,1,2,7,8,9]])
    now=origin[:,0,:,:3,3].flatten(1)
    prev[t==0]=now[t==0]
    close=next(x for x,z in np.flatnonzero(np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2) if z-x>=30)
    data.append(dict(y=y,origin=origin,tokens=obj['first'].half(),prev=prev,episode=torch.full((len(t),),i),batch=torch.full((len(t),),int(r['batch'])),offset=torch.tensor(t-close),time=torch.tensor(t)))
    if len(data)%20==0:print(split,len(data),flush=True)
 x={k:torch.cat([row[k] for row in data]) for k in data[0]}
 assert torch.isfinite(x['tokens']).all()
 path=R/'data'/f'{split}.pt'
 torch.save(x,path.with_suffix('.tmp'))
 path.with_suffix('.tmp').replace(path)
 print('PASS',split,x['tokens'].shape,flush=True)
if __name__=='__main__':packset(['pilot96','dev'][int(sys.argv[1])])

"""Training-only standardization for position displacement from measured wrists."""
from generalist_data import D,ROOT,manifest
from night_start import allowed
import torch
STATS=ROOT/'displacement-stats.pt'
def as_delta(code,context):
    return torch.cat((code[:,:,:6]-context[:,None,:6],code[:,:,6:]),-1)
def as_absolute(code,context):
    return torch.cat((code[:,:,:6]+context[:,None,:6],code[:,:,6:]),-1)
def compute():
    assert allowed(ROOT) and not STATS.exists()
    n=0;zero=0
    total=torch.zeros(6,dtype=torch.float64);squares=total.clone()
    for row in manifest():
        if row['split']!='train':continue
        i=int(row['episode'])
        d=torch.load(D/f'{i:03d}.pt',mmap=True,weights_only=True,map_location='cpu')
        assert not d['dev'].any() and (d['episode']==i).all()
        delta=as_delta(d['target'],d['context'])
        assert torch.allclose(as_absolute(delta,d['context']),d['target'],atol=2.e-7)
        x=delta[:,:,:6].reshape(-1,6).double()
        total+=x.sum(0);squares+=x.square().sum(0)
        n+=len(x)
        zero+=int((d['context'][0,18:95]==0).all())
    assert n==165913*16 and zero==131
    mu=total/n
    sd=((squares-n*mu.square())/(n-1)).sqrt()
    assert torch.isfinite(sd).all() and (sd>0).all()
    stats=dict(mu=mu.float(),sd=sd.clamp_min(.012).float(),training=n//16,episodes=802)
    torch.save(stats,STATS.with_suffix('.tmp'))
    STATS.with_suffix('.tmp').replace(STATS)
    print('Verified displacement round trips',n,zero,stats,flush=True)
if __name__=='__main__':compute()

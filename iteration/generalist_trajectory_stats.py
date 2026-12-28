"""Fit training-only coordinate and causal input statistics, verifying every example."""
import torch,hashlib
from generalist_data import manifest,D
from generalist_trajectory_codec import T,ST,feedback,absolute,encode
def read(p):return torch.load(p,weights_only=True,mmap=True,map_location='cpu')
def moments(x):
    x=x.double()
    return torch.stack((torch.ones_like(x).sum(0),x.sum(0),x.square().sum(0)))
def stats(s,floor):
    n,a,b=s;mu=a/n
    sd=((b-a.square()/n)/(n-1)).sqrt()
    assert torch.isfinite(sd).all() and (sd>0).all()
    return mu.float(),sd.clamp_min(floor).float()
def main():
    assert not ST.exists()
    torch.set_num_threads(1)
    m0=md=mp=0;n=0
    for row in manifest():
        if row['split']!='train':continue
        i=int(row['episode'])
        f=f'{i:03}.pt'
        old=read(D/f);d=read(T/'train'/f)
        assert d['action_hash']==row['action_hash'] and d['episode']==i
        y=old['target'];x=old['context'];p=d['feedback'][old['ix']]
        u=feedback(x,p)
        assert (u[0]==0).all() and (p[:,16:]==x[:,95:98]).all()
        code=encode(y,x)
        assert torch.allclose(absolute(code,x),y,atol=3.e-7,rtol=1.e-6)
        assert torch.equal(code[:,:,6:],y[:,:,6:])
        n+=len(y)
        m0+=moments(code[:,0,:6])
        md+=moments(code[:,1:,:6].flatten(0,1))
        mp+=moments(u)
    assert n==165913
    m0,s0=stats(m0,.006);md,sdiff=stats(md,.001);pm,ps=stats(mp,.006)
    out=dict(m0=m0,s0=s0,md=md,sdiff=sdiff,pm=pm,ps=ps,windows=n)
    print('PASS',out,flush=True)
    torch.save(out,ST.with_suffix('.tmp'))
    ST.with_suffix('.tmp').replace(ST)
if __name__=='__main__':main()

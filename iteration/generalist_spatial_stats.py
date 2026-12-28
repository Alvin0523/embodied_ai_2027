"""CPU-only. Compute relative pose scales from training windows and test inversion."""
from generalist_trajectory_data import T,D,load
from generalist_data import manifest
from generalist_pose_codec import features
from generalist_spatial_codec import encode,absolute
import torch
def sums(x):
    x=x.double()
    return x.sum(0),x.square().sum(0)
def result(a,b,n):return (a/n).float(),(((b-a.square()/n)/(n-1)).sqrt()).float()
def main():
    torch.set_num_threads(2)
    out=T/'fixed-poses.pt'
    assert not out.exists()
    p=q=0
    sums_x=[[0,0]for k in range(4)]
    n=0;err=0.
    for row in manifest():
        if row['split']!='train':continue
        i=int(row['episode'])
        name=f'{i:03}.pt'
        original=load(D/name)
        prior=load(T/'train'/name)['feedback'][original['ix']]
        x=original['context'];y=original['target']
        feat=features(x,prior)
        a,b=sums(feat)
        p+=a;q+=b;n+=len(x)
        for k in range(4):
            previous=bool(k%2);tool=k>=2
            code=encode(y,x,prior,previous,previous,tool)
            restored=absolute(code,x,prior,previous,previous,tool)
            err=max(err,float((restored-y).abs().max()))
            a,b=sums(code[:,:,:18])
            sums_x[k][0]+=a;sums_x[k][1]+=b
        if not i%160:print('Checked',i,len(x),err,flush=True)
    assert n==165913 and err<4.e-6
    pm,ps=result(p,q,n)
    outdict=dict(pm=pm,ps=ps.clamp_min(.003),n=n)
    for i,k in enumerate(('meas','cmd','meas_tool','cmd_tool')):
        mu,sd=result(*sums_x[i],n)
        assert torch.isfinite(mu).all() and torch.isfinite(sd).all()
        sd[:,:6].clamp_min_(.0015)
        sd[:,6:].clamp_min_(.004)
        outdict[k+'m']=mu;outdict[k+'s']=sd
        print(k,'h0',sd[0,:6],'h15',sd[15,:6],'median R scale',sd[0,6:].median(),flush=True)
    tmp=out.with_suffix('.tmp')
    torch.save(outdict,tmp);tmp.replace(out)
    print('PASS',n,err,flush=True)
if __name__=='__main__':main()

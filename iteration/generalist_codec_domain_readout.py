"""Evaluate a vision-only pose readout offline on archived data. No model is exported."""
import numpy as np
import torch
from torch.nn.functional import layer_norm
from generalist_codec_domain_motion import read,queries,roots,labels,save,ROOT,J

def pools(h):
    x=h.reshape(-1,3,8,8,2048).float()
    q=x.reshape(-1,3,2,4,2,4,2048).mean((3,5))
    def flat(z):return layer_norm(z,(2048,)).flatten(1)
    return {'head_mean':flat(x[:,0].mean((1,2))),'head_2x2':flat(q[:,0]),'all_mean':flat(x.mean((2,3))),'all_2x2':flat(q)}
def data():
    examples=[]
    for split in ('train','dev'):
        cohort=sorted(roots(split))
        assert len(cohort)==(131 if split=='train' else 4)
        for n in cohort:
            z=read(J/f'{n:03}.pt')
            assert not z['raw'][0].any()
            pose,_=labels(n,split)
            ticks=z['ix'][(z['ix']<=160)&(z['ix']%12==0)]
            loc=torch.searchsorted(z['ix'],ticks)
            assert (ticks==z['ix'][loc]).all() and len(ticks)==14
            h=z['vl'][loc][z['image'][loc].bool()]
            examples.append(dict(y=torch.tensor(pose[ticks.numpy()]),t=ticks,**pools(h)))
    query=queries()
    native=read(ROOT/'domain-native.pt')
    examples.append(dict(y=torch.tensor(np.stack([query[k] for k in ('6361','5523')])),t=torch.zeros(2,dtype=torch.int64),**pools(torch.stack([native['1'],native['2']]))))
    return {k:torch.cat([x[k] for x in examples],0) for k in examples[0]}
def ridge(f,y,n,reg):
    x=f-f[:n].mean(0,keepdims=True)
    x=x/x[:n].square().sum(1).mean().sqrt()
    s=x@x[:n].T
    z=s[:n].double()+torch.eye(n,dtype=torch.double)*reg
    intercept=y[:n].mean(0)
    w=torch.linalg.solve(z,y[:n]-intercept)
    return intercept+s[n:].double()@w

def report(y,p,t):
    err=y-p
    def summary(d):
        val=torch.stack([d[:,:2].norm(dim=1)*1e3,torch.rad2deg(d[:,2]).abs()],1)
        return val.mean(0).numpy()
    return dict(dev_mean=summary(err[:-2]),dev_earliest_mean=summary(err[:-2][t[:-2]<=24]),
        dev_zero_mean=summary(err[:-2][t[:-2]==0]),live_predictions=p[-2:].numpy(),live_errors_mm=np.linalg.norm(err[-2:,:2].numpy(),axis=1)*1000,live_abs_deg=np.rad2deg(abs(err[-2:,2].numpy())))
def main():
    torch.set_num_threads(1)
    d=data();n=131*14
    assert len(d['y'])==n+58
    out={}
    for keep in ('all','near'):
        cutoff=d['y'][:n,:2].norm(dim=1)<=.2 if keep=='near' else torch.ones(n,dtype=torch.bool)
        ntrain=int(cutoff.sum());select=torch.cat([cutoff,torch.ones(58,dtype=torch.bool)])
        y=d['y'][select];t=d['t'][select][ntrain:]
        r={'zero':report(y[ntrain:],torch.zeros_like(y[ntrain:]),t)}
        for k in ('head_mean','head_2x2','all_mean','all_2x2'):
            for reg in (.1,1):
                pred=ridge(d[k][select],y,ntrain,reg)
                r[k+'_'+str(reg)]=report(y[ntrain:],pred,t)
        for k,v in r.items():
            print(keep,k,'dev first ≤24',v['dev_earliest_mean'].round(1),'live',v['live_errors_mm'].round(1),v['live_abs_deg'].round(2),flush=True)
        out[keep]=dict(n_train=ntrain,metrics=r)
    save('domain-readout.json',dict(analysis=out,live=queries(),note='CPU offline fit for frozen GR00T native RGB features only. 131 matched train starts, 4 held-out dev episodes, 2 previously recorded resets. Live labels measured relative to the nominal demonstration origin. Training and dev labels from integrated commands and subject to drift. NEAR changes only the training rows to those within 20 cm estimated motion. Output is a diagnostic only.'))
if __name__=='__main__':main()

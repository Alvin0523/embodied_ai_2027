"""CPU-only paired grouped readout of visual handle marks on actual training episodes.

The original recording that produced all 2,048 synthetic renders is excluded from
every real fold. Neither episode number nor observation index enters any predictor.
"""
from pathlib import Path
import time, json
import torch,numpy as np
A=Path('out/recheck/generalist-render/bar-v1/aug')
def load(k):return torch.load(A/f'{k}.pt',weights_only=True,map_location='cpu',mmap=True)
def predict(g,y,tr,te,w):
    # Center and scale on training rows alone, with a per-row sample weight.
    weight=w/w.sum()
    K=g[:,tr]
    K-= (K@weight)[:,None]
    K-= (weight@K[tr])[None,:]
    K/= K[tr].diagonal().dot(weight)
    mu=weight@y[tr]
    mat=K[tr]
    mat.diagonal().add_(.1/w)
    beta=torch.cholesky_solve(y[tr]-mu,torch.linalg.cholesky(mat))
    return K[te]@beta+mu
def fit(a,s):
    g=load('grams')
    n=len(a['y']); y=torch.cat((a['y'],s['y'])).double().flatten(1)
    assert g.shape==(len(y),len(y)) and len(y)==n+2048
    ids=a['ep'].unique().numpy()
    assert len(ids)==215 and 1 not in ids
    groups={r['episode']:r['action_hash'] for r in json.loads((A.parent/'index.json').read_text())['records']}
    assert len(set(groups.values()))==216 and set(ids)==set(groups)-{1}
    folds=np.random.default_rng(20261229).permutation(ids)
    out={w:torch.full_like(y[:n],float('nan')) for w in (0.,.1,1.)}
    start=time.monotonic()
    for j in range(5):
        m=torch.isin(a['ep'],torch.from_numpy(folds[j::5]))
        te=torch.where(m)[0]
        tr=torch.where(~m)[0]
        for w,p in out.items():
            idx=tr if not w else torch.cat([tr,torch.arange(n,len(y))])
            weights=torch.ones(len(idx),dtype=g.dtype)
            if w:weights[len(tr):]=w
            p[te]=predict(g,y,idx,te,weights)
        print(j,'elapsed',round(time.monotonic()-start,2),flush=True)
    assert all(p.isfinite().all()for p in out.values())
    return {w:1000*(p-y[:n]).reshape(-1,2,3).norm(dim=2).numpy() for w,p in out.items()}
def report(a,err):
    t=a['ix'].numpy();lag=a['offset'].numpy();zero=a['first'].numpy()==1
    ep=a['ep'].numpy()
    sets={'reset':(t==0)&zero,'start_nonzero':(t==0)&~zero,
          'travel':(t>0)&(t<=112)&(lag<-47),'near':(lag>=-47)&(lag<=0),
          'rise':lag>0,'all':t>=0}
    metrics={}
    for tag,keep in sets.items():
        groups=np.unique(ep[keep]); B=np.random.default_rng(20261229).integers(0,len(groups),(2000,len(groups)))
        m={'n':int(keep.sum()),'groups':len(groups)}
        for w,e in err.items():
            v=e[keep]
            delta=np.array([(e[keep&(ep==i)]-err[0.][keep&(ep==i)]).mean()for i in groups])
            m[str(w)]=dict(mean=float(v.mean()),p50_p90=np.percentile(v,[50,90]).tolist(),
                           mean_delta_episode=float(delta.mean()),
                           paired_mean_delta_ci=np.percentile(delta[B].mean(1),[2.5,97.5]).tolist())
        metrics[tag]=m
        print(tag,m['n'],{k:[round(x,2)for x in [m[k]['mean'], *m[k]['p50_p90'],*m[k]['paired_mean_delta_ci']]]for k in ('0.0','0.1','1.0')},flush=True)
    return metrics
if __name__=='__main__':
    torch.set_num_threads(1)
    a,s=load('actual'),load('synthetic')
    score=report(a,fit(a,s))
    doc=dict(seed=20261229,protocol='5 action-hash disjoint fit folds of 215 training episodes, source episode 1 excluded. All 2048 training-only synthetic views from ep1 added to fit only, weights 0/.1/1. Head-only GR00T 4x4 pooled ridge, lambda=.1. Bilateral bar xyz Euclidean mm. Mean delta CI bootstrapped across episodes. No dev/test or live runs.',scores=score)
    with (A/'results.json').open('x') as f:json.dump(doc,f,indent=2,allow_nan=False)

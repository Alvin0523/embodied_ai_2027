"""Nested grouped validation of learned global fusion of two geometric training readouts."""
from generalist_codec_observe import *
def block(a,g,tr,te):
    # The head view predicts bar positions. Each wrist view predicts the local
    # residual for that hand. Both target sides are always used.
    head=a['bar'].double().flatten(1)
    direct=a['residual'].double()
    def ridge(k,y):
        K=center(g[k],tr);b=y[tr].mean(0)
        w=torch.cholesky_solve(y[tr]-b,torch.linalg.cholesky(K[tr]+.1*torch.eye(len(tr),dtype=torch.double)))
        return K[te]@w+b
    h=a['pad'][te].double()-ridge('head',head).reshape(-1,2,3)
    w=torch.stack([ridge(k,direct[:,i])for i,k in enumerate(('left','right'))],1)
    return h,w
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'meta.pt')
    g=load(ROOT/'gram-4.pt')
    n=len(a['ix'])
    target=a['residual'].double()
    pred=torch.zeros_like(target);base=torch.zeros_like(target);coefs=[]
    for i,(tr,te) in enumerate(folds(a,20261229)):
        train=a['episode'][tr].unique()
        group=torch.randperm(len(train),generator=torch.Generator().manual_seed(i+20261229))%3
        hh=torch.zeros_like(target);ww=torch.zeros_like(target)
        for j in range(3):
            held=torch.isin(a['episode'][tr],train[group==j])
            fit=tr[~held];val=tr[held]
            assert not torch.isin(a['episode'][val],a['episode'][fit]).any()
            hh[val],ww[val]=block(a,g,fit,val)
        x=ww[tr]-hh[tr];y=target[tr]-hh[tr]
        beta=((x*y).sum()/x.square().sum()).item()
        h,w=block(a,g,tr,te);base[te]=h
        pred[te]=h+beta*(w-h)
        coefs.append(beta);print('Fit wrist weight',round(beta,3),flush=True)
    ix=torch.arange(n);who=a['role']
    reports={}
    near=(a['lag']>=-32)&(a['lag']<=0)
    for key,m in [('travel',a['lag']<=-48),('near',near),('rise',a['lag']>0)]:
        errors=[(p-target).norm(dim=-1)[ix,who][m].numpy()*1000 for p in (base,pred)]
        diff=(errors[1]-errors[0]).reshape(216,3).mean(1)
        draws=np.random.default_rng(20261229).integers(0,216,(2000,216))
        reports[key]=dict(p50_p90=np.percentile(errors,[50,90],axis=1).T,
             frac20=[(err<20).mean()for err in errors],mean_difference_mm=diff.mean(),ci=np.percentile(diff[draws].mean(1),[2.5,97.5]))
        print(key,reports[key])
    emit(ROOT/'fusion.json',dict(results=reports,weights=coefs,
        note='Nested grouped by action hash. Each outer training fold uses three inner folds to fit a single global least-squares fusion coefficient across both hands and all samples equally. All labels for the outer test fold are hidden. The head camera predicts both bar positions, then public FK supplies pad position. Each wrist camera predicts its own side residual directly. Results are ordered head-only FK reference then fusion. No action paths, servo rules or stage-dependent switching.'))
if __name__=='__main__':main()

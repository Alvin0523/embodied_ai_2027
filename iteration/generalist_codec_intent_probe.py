"""CPU diagnostics on 216 training demonstrations. No scorer, control actions or absolute timing features."""
from generalist_codec_intent_cache import *
from collections import Counter
SEED=20261228
RULE={0:'3-way',1:'old-vs-replacement',2:'similar-right',3:'matched-grip'}
def layouts(a):
    ids=a['episode'].tolist()
    def group(e):
        if e==1:
            import sys
            sys.path.append("ecm2027_sim_track/.venv/lib/python3.12/site-packages")
            import h5py
            from scipy.spatial.transform import Rotation
            with h5py.File("pilot/original1/galbot_success.hdf5","r") as f:
                p=f["data/demo_0/initial_state/rigid_object/spongebody/root_pose"][()].ravel()
            return tuple(np.r_[p[:3],Rotation.from_quat(p[3:]).as_euler("xyz",degrees=True)[2]].round(4))
        p=ROOT.parent/'measured/ready'/f'{e:03}.json'
        r=read(p)
        assert r['episode']==e and r['split']=='train'
        return tuple(np.array(r['geometry']['sponge']['initial']).round(4))
    groups=[group(e) for e in ids]
    keys=sorted(set(groups));print('layouts',len(keys),flush=True)
    return np.array([keys.index(x) for x in groups])
def folds(labels):
    keys,ix=np.unique(labels,return_inverse=True)
    return np.random.default_rng(SEED).permutation(len(keys))[ix]%5
def grams(vl):
    assert vl.ndim==6
    out={}
    for l,sec in enumerate(LAGS):
        x=vl[:,l].float().flatten(2)
        by_camera=torch.bmm(x.transpose(0,1),x.transpose(0,1).transpose(1,2)).double()
        if not l:
            out.update(dict(zip(['head','left','right'],by_camera)))
        out[f'v{sec//50}']=by_camera.sum(0)
    return out
def standard(x,tr):
    z=(x.double()-x[tr].double().mean(0))/x[tr].double().std(0).clamp_min(.02)
    return z@z.T
def centered(g,tr):
    c=g[:,tr]
    c=c-c.mean(1,keepdim=True)
    c=c-c[tr].mean(0,keepdim=True)
    return c/c[tr].diagonal().mean().clamp_min(1e-8)
def kernels(d,tr):
    a=d['v0'];p=d['prop']
    yield 'grip',d['grip']
    yield 'proprio',p
    yield 'head',d['head']
    yield 'left',d['left']
    yield 'right',d['right']
    yield 'all',a
    yield 'all+proprio',(a+p)/2
    lags=[]
    for sec in (1,2,4,8):
        lags.append(d[f'v{sec}'])
        h=sum(lags)/len(lags)
        yield 'all+proprio+through'+str(sec),(a+p+h)/3
        if sec==8:
            yield 'all+through8',(a+h)/2
            yield 'history',h
def scores(y,fold,gv,prop,grip):
    labels=torch.nn.functional.one_hot(y).double()
    results={}
    for f in range(5):
        tr=torch.where(fold!=f)[0];te=torch.where(fold==f)[0]
        assert set(y[tr].tolist())==set(y.tolist()) and len(te)
        avg=labels[tr].mean(0)
        target=labels[tr]-avg
        d={k:centered(g,tr) for k,g in gv.items()}
        d.update(prop=centered(standard(prop,tr),tr),grip=centered(standard(grip,tr),tr))
        eye=.1*torch.eye(len(tr),dtype=torch.double)
        for name,kernel in kernels(d,tr):
            pred=results.setdefault(name,torch.zeros_like(labels))
            pred[te]=kernel[te]@torch.linalg.solve(kernel[tr]+eye,target)+avg
    return results
def metrics(y,results,mask,group):
    cls=torch.unique(y)
    groups,ix=np.unique(group[mask],return_inverse=True)
    y=y[mask];n=len(y)
    if not n:return {}
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(groups),size=(1000,len(groups)))
    def by_group(x):return np.bincount(ix,weights=x.numpy())[draws].sum(1)
    sizes=by_group(torch.ones(len(y)))
    base=by_group(results['all+proprio'][mask].argmax(1)==y)
    out={}
    for name,pred in results.items():
        predicted=pred[mask].argmax(1)
        succ=predicted==y
        balanced=np.mean([succ[y==v].float().mean().item() for v in cls if (y==v).any()])
        conf=torch.bincount(len(cls)*y+predicted,minlength=len(cls)**2).reshape(len(cls),len(cls))
        out[name]=dict(correct=succ.sum().item(),n=n,acc=succ.double().mean().item(),balanced=balanced,
                       delta95=np.quantile((by_group(succ)-base)/sizes,[.025,.975]),conf=conf.tolist())
    return out
def compact(d):
    return ' '.join(f"{k}={v['acc']*100:.1f}" for k,v in d.items() if k in ('grip','all','proprio','head','right','all+proprio','all+proprio+through8'))
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'native.pt');lay=layouts(a)
    recs=read(ROOT/'events.json')['records'];assert a['episode'].tolist()==[r['episode'] for r in recs]
    report=dict(note='Training-only grouped 5-fold OOF readouts. Linear kernel ridge, fixed 0.1 regularization after training-only kernel centering and trace scaling. Time, identifiers, future events, outcomes and labels never used as model inputs. Causal lags 50,100,200,400 ticks, cached observations selected at or before target ticks. Target label is the demonstrated motion-attributed object identity, not task outcome.',results={})
    for c,name in enumerate(CASES):
        valid=a['eligible'][:,c].all(1)
        if c in (2,4):valid&=a['loaded'][:,c].all(1)
        n=int(valid.sum());start=time.monotonic()
        gv=grams(a['vl'][valid,c].flatten(0,1))
        labels=torch.arange(3).repeat(n)
        out={}
        for test in ['3-way','old-vs-replacement']:
            take=torch.arange(len(labels)) if test=='3-way' else torch.where(labels!=1)[0]
            y=labels[take] if test=='3-way' else labels[take]//2
            gp={k:g[take][:,take] for k,g in gv.items()}
            feat=[a[k][valid,c].flatten(0,1)[take] for k in ('prop','grip')]
            hands=a['hand'][valid,c].flatten(0,1)[take]
            for split,group in [('layout',lay),('episode',a['episode'].numpy())]:
                group=np.repeat(group[valid.numpy()],3)[take.numpy()]
                fold=torch.tensor(folds(group))
                pred=scores(y,fold,gp,*feat)
                results=metrics(y,pred,torch.ones(len(y),dtype=torch.bool),group)
                out[split+'/'+test]=results
                if test=='old-vs-replacement':
                    k=gp['v0'];norm=k.diag().sqrt()
                    cos=k/norm[None,:]/norm[:,None]
                    sim=cos.masked_fill((y[:,None]==y[None,:])|(fold[:,None]==fold[None,:]),-torch.inf).amax(1)
                    similar=torch.zeros_like(y,dtype=torch.bool)
                    for z in [0,1]:
                        val=sim[(y==z)&(hands==1)]
                        similar|=(y==z)&(hands==1)&(sim>=torch.quantile(val,.667))
                    out[split+'/visually-similar']=metrics(y,pred,similar,group)
                    if c in (2,4):
                        right_width=feat[1][:,1]
                        ok=(hands==1)&(right_width>=1.55)&(right_width<=1.64)
                        paired=ok.reshape(n,2).all(1).repeat_interleave(2)
                        out[split+'/matched-grip']=metrics(y,pred,paired,group)
                if split=='layout':print(name,test,n,compact(results),flush=True)
        report['results'][name]=dict(metrics=out,episodes=n,gap=np.percentile(a['grip_gap'][valid,c].numpy(),[0,50,100]),
            max_lag_overshoot=(a['actual'][valid,c,:,None]-a['prior_ticks'][valid,c]-torch.tensor(LAGS)).max().item())
        emit(ROOT/'probe.json',report)
        print('elapsed',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()

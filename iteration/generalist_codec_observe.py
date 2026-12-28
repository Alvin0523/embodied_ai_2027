"""Episode-hash-held-out hand-to-handle readouts. No role, tick, camera pose, odometry, or geometry labels as inputs."""
from generalist_codec_observe_cache import *
def folds(data,seed):
    episodes=data['episode'].unique().numpy()
    hashes=read(ROOT/'index.json')
    digest=dict(zip(hashes['episodes'],hashes['action_hashes']))
    assert len(set(digest.values()))==216
    g=np.random.default_rng(seed).permutation(episodes)
    for f in range(5):
        keep=torch.isin(data['episode'],torch.from_numpy(g[f::5]))
        te=torch.where(keep)[0];tr=torch.where(~keep)[0]
        assert not {digest[i]for i in data['episode'][tr].tolist()}.intersection(digest[i]for i in data['episode'][te].tolist())
        yield tr,te
def center(g,tr):
    k=g[:,tr]
    k=k-k.mean(1,keepdim=True);k=k-k[tr].mean(0,keepdim=True)
    return k/k[tr].diagonal().mean().clamp_min(1e-12)
def standard(x,tr):
    x=x.double();z=(x-x[tr].mean(0))/x[tr].std(0).clamp_min(.02)
    k=z@z[tr].T
    return k/k[tr].diagonal().mean().clamp_min(1e-12)
def inputs(a,tr):
    q=a['q'];ctx=a['context'].reshape(len(q),5,98);pad=a['pad'].flatten(1)
    clean=torch.cat((q[:,:1],q[:,5:6],q[:,46:]),1)
    x=torch.cat((ctx[:,:,:24],ctx[:,:,64:]),2)
    fk=torch.cat((ctx[:,0,:18],clean,pad),1)
    return {k:standard(z,tr) for k,z in [('q',q),('clean',clean),('fk',fk),
        ('history',torch.cat((x.flatten(1),a['prior'],pad),1))]}
def gather(a,tr,v):
    prop=inputs(a,tr)
    yield from prop.items()
    for side,grams in v.items():
        d={k:center(g,tr)for k,g in grams.items()}
        for tag,blocks in [('head',['head']),('wrists',['left','right']),('all',['left','right','head'])]:
            name=f'{tag}{side}'
            vis=sum(d[k]for k in blocks)/len(blocks)
            yield name,vis
            yield 'fk+'+name,(vis+prop['fk'])/2
            if tag=='all':
                yield 'q+'+name,(vis+prop['q'])/2
                yield 'history+'+name,(vis+prop['history'])/2
def predict(a,v):
    y=torch.cat((a['residual'].flatten(1),a['bar'].flatten(1)),1).double()
    results={};started=time.monotonic()
    for f,(tr,te) in enumerate(folds(a,20261229)):
        ctr=y[tr].mean(0)
        scale=.1*torch.eye(len(tr),dtype=torch.double)
        for name,K in gather(a,tr,v):
            pred=results.setdefault(name,torch.zeros_like(y))
            gram=K[tr]+scale
            fit=torch.cholesky_solve(y[tr]-ctr,torch.linalg.cholesky(gram))
            pred[te]=K[te]@fit+ctr
        print('Fold',f,'elapsed',round(time.monotonic()-started,1),flush=True)
    return results
def combine(a,pred):
    direct=pred[:,:6].reshape(-1,2,3)-a['residual'].double()
    recon=a['pad'].double()-pred[:,6:].reshape(-1,2,3)-a['residual'].double()
    return dict(direct=direct,bar_fk=recon)
def evaluate(a,results):
    metrics={}
    for k,out in results.items():
        for method,delta in combine(a,out).items():
            err=delta.norm(dim=-1)*1000
            active=err[torch.arange(len(err)),a['role']]
            passive=err[torch.arange(len(err)),1-a['role']]
            info={}
            sets={'all':a['ix']>=0,'travel':a['lag']<=-48,'near':(a['lag']>=-32)&(a['lag']<=0),'rise':a['lag']>0}
            for name,mask in sets.items():
                v=active[mask].numpy();xyz=delta[torch.arange(len(err)),a['role']][mask].abs().numpy()*1000
                info[name]=dict(n=len(v),p50_p90=np.percentile(v,[50,90]),mean=v.mean(),
                     within20=(v<20).mean(),other=np.percentile(passive[mask].numpy(),[50,90]),all=np.percentile(err[mask].numpy(),[50,90]),
                     median_abs_xyz=np.median(xyz,axis=0))
            metrics[k+'/'+method]=info
    return metrics
def boot(a,results):
    mask=(a['lag']>=-32)&(a['lag']<=0)
    groups=a['episode'][mask].unique()
    draws=np.random.default_rng(20261229).integers(0,len(groups),size=(1500,len(groups)))
    scores={}
    for key,out in results.items():
        for method,err in combine(a,out).items():
            active=err.norm(dim=-1)[torch.arange(len(err)),a['role']][mask].numpy()*1000
            scores[key+'/'+method]=active.reshape(-1,3)
    ci={}
    for k,l in [('fk+all8/bar_fk','fk+all4/bar_fk'),('all8/bar_fk','all4/bar_fk'),('fk+all4/bar_fk','fk/bar_fk'),
                ('all4/bar_fk','all4/direct'),('head4/bar_fk','wrists4/bar_fk'),('history+all4/bar_fk','history/bar_fk')]:
        if k not in scores or l not in scores:continue
        diff=(scores[k]-scores[l]).mean(1)
        ci[k+' minus '+l]=dict(mean=diff.mean(),ci95=np.percentile(diff[draws].mean(1),[2.5,97.5]))
    return ci
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'meta.pt')
    assert len(a['episode'])==216*len(LAGS)
    grams={i:load(ROOT/f'gram-{i}.pt')for i in (4,8)}
    results=predict(a,grams)
    m=evaluate(a,results);ci=boot(a,results)
    for k,v in m.items():
        if k.endswith('/bar_fk')or k in ('q/direct','fk/direct','all4/direct','all8/direct','fk+all8/direct','fk+all4/direct'):
            print(k,'median/p90 mm',' '.join(name+'='+str(np.round(v[name]['p50_p90'],1))for name in ('travel','near','rise')),flush=True)
    print(ci)
    emit(ROOT/'results.json',dict(metrics=m,ci=ci,n=len(a['episode']),seed=20261229,note='Five action-hash-disjoint folds, no absolute time, scene, label, role or motion outcome in features. Held-out observations at one existing visual query at or before each of nine relative offsets from verified 1 cm opening. Targets include both pad minus bar vectors, expressed in the current robot base. Direct predicts this residual. Bar_fk predicts bar positions, then subtracts them from measured public FK pad locations. Active side used only for reporting. V6 pooling followed by layer norm is reproduced before its learned projection. 8x8 preserves all image patches, normalized over the 2048 channels individually. No weights previously trained on these episodes.'))
    torch.save(results,ROOT/'oof.pt')
if __name__=='__main__':main()

"""Single pass over all cached training windows, starting at the validated opener."""
from joint_model import *
from joint_eval import Joint
from contact_frames import index
import math
D=Path('out/transfer')
def fit(i,*,feedback_study=None,with_history=False):
    source=Path('out/joint-drive')
    c=Joint(0,3000,output=source)
    c.check()
    h,ad,stats=c.h,c.ad,c.stats
    heads,_=setup(h,'projection')
    seed=[81,109][i//2]; focus=bool(i%2)
    torch.manual_seed(seed)
    train=[r for r in index() if r['split']=='train']
    ids={int(r['episode']) for r in train}
    assert len(ids)==len(train)==802 and {int(r['batch']) for r in train}=={1,2,3,4}
    dev=data('dev')
    if feedback_study is not None:
        assert feedback_study in range(4) and i==2*(feedback_study//2)+1 and focus
        # Hold input representation fixed for validation of both training methods.
        dev['ctx'][:,-6:]=0.
        mask_rng=torch.Generator(device='cuda').manual_seed(seed+200)
        root=Path('out/approach-study/confirm')
        if with_history:
            from history_cue import Cue,add,LAGS
            assert feedback_study in (0,2)
            add(dev)
            ad=Cue(ad)
        folder='hfit' if with_history else 'fit'
        save=root/folder/f"{feedback_study}-{os.environ['SLURM_JOB_ID']}"
        save.mkdir()
    assert ids.isdisjoint(dev['episode'].unique().tolist())
    rng=torch.Generator().manual_seed(seed)
    order=torch.randperm(802,generator=rng).tolist()
    chunks=[order[j::16] for j in range(16)]
    dest=D/'models'/str(i) if feedback_study is None else save;dest.mkdir(exist_ok=True)
    opt=torch.optim.AdamW([dict(params=list(heads.values())),dict(params=list(ad.parameters()))],lr=1e-5,weight_decay=0,fused=True)
    params=list(heads.values())+list(ad.parameters())
    emb=torch.full((12,),10,device='cuda',dtype=torch.long)
    digest=hashlib.sha256()
    elapsed=time.time();n=0;seen=0;count=0
    for shard,indices in enumerate(chunks):
        if any((p/'STOP').exists() for p in (D,J,source)):raise RuntimeError('Stopped')
        if feedback_study is not None and (root.parent/'STOP').exists():raise RuntimeError('Stopped')
        rows=[train[k] for k in indices]
        ds=data('transfer',rows)
        if feedback_study is not None:
            hide=torch.rand(len(ds['ctx']),generator=mask_rng,device='cuda') < (.5 if feedback_study%2 else 1.)
            ds['ctx'][hide,-6:]=0.
            if with_history:add(ds)
        y=target(ds['y'],ds['origin'])
        z=((y-stats['mu'])/stats['sd']).clamp(-7,7)
        perm=torch.randperm(len(z),generator=rng)
        match=torch.stack([ds['episode'].cpu(),ds['ix'].cpu()],1)[perm]
        digest.update(match.numpy().tobytes())
        batches=torch.cat((perm,perm[:(-len(perm))%12])).reshape(-1,12).cuda()
        for u,j in enumerate(batches):
            frac=(shard+u/len(batches))/len(chunks)
            scale=min(1.,.10+frac/.035)*(.1+.9*(1+math.cos(math.pi*frac))*.5)
            for g,lr in zip(opt.param_groups,[1.5e-5,8e-5]):g['lr']=lr*scale
            d=select(ds,j);t=torch.rand(12,1,1,device='cuda');eps=torch.randn_like(z[j])
            eps[::4]=0;t[::4]=0
            with torch.autocast('cuda',dtype=torch.bfloat16):
                obj=loss(h,ad,d,z[j],eps,t,emb,moving_weight=True,focus_grip=focus)
            opt.zero_grad(set_to_none=True);obj.backward()
            if not n:assert any(p.grad is not None and p.grad[10].abs().max()>0 for p in heads.values())
            if with_history and not n:assert ad.W.grad is not None and torch.isfinite(ad.W.grad).all() and ad.W.grad.abs().max()>0
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            n+=1
            if n==1 or n%500==0:print('update',n,float(obj),round(time.time()-elapsed,1),flush=True)
        seen+=len(rows);count+=len(z)
        del ds,y,z,d,batches
        info=dict(mode='projection',seed=27,parent='drive-0-3000',continuation_seed=seed,focus_grip=focus,draw_hash=digest.hexdigest(),step=n,episodes=seen,windows=count,shards=shard+1)
        if feedback_study is not None:
            info.update(k=feedback_study,training_mask_probability=.5 if feedback_study%2 else 1.,validation_mask=True)
        if with_history:info.update(k=feedback_study//2,lags=list(LAGS),history_parameter_count=ad.W.numel())
        atomic(dest/'progress.json',info)
        print('covered',seen,count,n,flush=True)
        if shard in (7,15):
            info['dev']=metrics(h,ad,dev,stats)
            path=dest/f'0-{n}.pt'
            payload=dict(info=info,heads={k:p[10].detach().cpu() for k,p in heads.items()},stats=stats,adapter=ad.state_dict())
            if with_history:
                payload.update(adapter=ad.current.state_dict(),history=ad.W.detach().cpu())
            torch.save(payload,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
            atomic(path.with_suffix('.json'),info)
    assert info['episodes']==802
    if feedback_study is not None:
        parent=json.loads((D/'models'/str(i)/'ready.json').read_text())
        assert all(info[k]==parent[k] for k in ('draw_hash','episodes','windows','step','continuation_seed','focus_grip'))
    atomic(dest/'ready.json',info)
    print('PASS',info,flush=True)
if __name__=='__main__':fit(int(sys.argv[1]))

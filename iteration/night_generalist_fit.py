"""Controlled full-training-split comparison on a single GR00T action expert."""
from generalist_fit import *
from collections import Counter

def batch_rows(data,rng,b):
    # Every cached window appears, including unsuccessful, repeated and reopening motions.
    # Add matched demonstrations of changes of grasp and nonstationary base motion.
    n=len(data['ix'])
    ids=torch.arange(n)
    edge=ids[data['edge'].cpu()]
    moving=ids[data['target'][:,0,18:21].norm(dim=-1).cpu()>.04]
    take=[ids]
    for group in (edge,moving):
        if len(group):take.append(group[torch.randint(len(group),(n//8,),generator=rng)])
    all_ids=torch.cat(take)
    order=all_ids[torch.randperm(len(all_ids),generator=rng)]
    rem=(-len(order))%b
    return torch.cat([order,order[:rem]]).reshape(-1,b)
def main():
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    spec,dest,m=startup(root)
    # GR00T initialization reseeds torch. Reinitialize the new trainable adapter only.
    from generalist_model import Context
    m.cue=Context(spec['history']).cuda()
    torch.manual_seed(spec['seed'])
    rows=manifest()
    tr=[r for r in rows if r['split']=='train']
    va=[r for r in rows if r['split']=='dev']
    assert len(tr)==802 and len(va)==49
    opt,params,rates=optimizer(m)
    dscheck=pack(va,dev=True,thin=10)
    seed=spec['seed']
    rng=torch.Generator().manual_seed(seed)
    print('dev-loaded',len(dscheck['ix']),'trainable',sum(v.numel() for v in params),flush=True)
    epochs=spec['epochs']
    digest=hashlib.sha256()
    start=time.time()
    steps=0
    previous=[]
    for epoch in range(epochs):
        perm=torch.randperm(len(tr),generator=rng).tolist()
        parts=[perm[k::12] for k in range(12)]
        seen=[];windows=0;examples=0
        for phase,group in enumerate(parts):
            assert allowed(root) and allowed(ROOT)
            before=time.time()
            ds=pack([tr[j] for j in group])
            seen.extend([int(tr[j]['episode']) for j in group])
            windows+=len(ds['ix'])
            batches=batch_rows(ds,rng,spec['batch'])
            examples+=batches.numel()
            ids=torch.stack([ds['episode'].cpu(),ds['ix'].cpu()],1)
            digest.update(ids[batches.flatten()].numpy().tobytes())
            batches=batches.cuda()
            print('loaded',epoch,phase,len(ds['ix']),'windows in',round(time.time()-before,2),'s',flush=True)
            m.cue.train()
            running=[]
            for k,idx in enumerate(batches):
                frac=(epoch+(phase+k/len(batches))/len(parts))/epochs
                mult=min(1.,.12+frac/.04)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
                for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
                d=select(ds,idx)
                r=step(m,d,opt,params)
                if steps==0:check_grad(m)
                steps+=1;running.append(r)
                if steps==1 or steps%200==0:
                    assert allowed(root) and allowed(ROOT)
                    print('update',steps,'loss aux norm',torch.stack(running[-100:]).mean(0).tolist(),'elapsed',round(time.time()-start,1),'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
            info=dict(study='fit',name=spec['name'],source=spec['source'],epochs_completed=epoch,shards=len(parts),shards_done=phase+1,
                      step=steps,episodes=len(seen),windows=windows,examples=examples,draw=digest.hexdigest(),
                      avg_loss_aux_norm=torch.stack(running).mean(0).tolist(),seconds=round(time.time()-start,1))
            del d,ds,batches,running
            if phase==len(parts)-1:
                assert len(set(seen))==802 and windows==165913
                info['epochs_completed']=epoch+1
            if phase in (2,5,11):
                info['dev']=score(m,dscheck)
                print('dev',info['dev']['drive'],info['dev']['all'],flush=True)
                name=f"epoch-{epoch+1}-shard-{phase+1}"
                save(m,dest,name,info)
                previous.append(name)
            atomic(dest/'progress.json',json.dumps(info,indent=2,allow_nan=False))
            print('covered',len(seen),windows,steps,flush=True)
    info.update(checkpoints=previous)
    atomic(dest/'summary.json',json.dumps(info,indent=2,allow_nan=False))
    print('PASS',spec['name'],steps,flush=True)
if __name__=='__main__':main()


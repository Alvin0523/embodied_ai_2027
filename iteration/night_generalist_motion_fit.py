"""Matched full-split studies of translation coordinates and state reliability."""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,hashlib,read,atomic,allowed,checksum,
    optimizer,step,score,check_grad,save,pack,select,manifest,unpack)
from night_generalist_fit import batch_rows
from generalist_motion import Expert

@torch.inference_mode()
def evaluate(m,d):
    metrics=score(m,d)
    matcher=(d['context'][:,18:95]==0).all(1)&(d['ix']==0)
    if matcher.any():
        y=select(d,matcher)
        raw=m.predict_raw(y)
        code=m.coordinates(raw,y['context'])
        truth=y['target']
        assert torch.equal(raw[:,:,6:],code[:,:,6:])
        zero=y['context'][:,None,:6]
        def mm(x):
            return ((x[:,:1,:6]-zero).reshape(-1,2,3).norm(dim=-1).mean(0)*1000).tolist()
        metrics['zero_reset']=dict(n=len(raw),first_mm=mm(code),target_mm=mm(truth),
            avg_linear=float(code[:,:,18:20].norm(dim=-1).mean()),
            target_linear=float(truth[:,:,18:20].norm(dim=-1).mean()))
    return metrics

def startup(root):
    assert allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    torch.set_num_threads(3)
    for path,c in spec.get('files',{}).items():assert checksum(Path(path))==c,path
    print('GPU',torch.cuda.get_device_name(),spec['name'],flush=True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    m=Expert(spec)
    torch.manual_seed(spec['seed'])
    return spec,dest,m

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
                info['dev']=evaluate(m,dscheck)
                print('matched-reset',info['dev'].get('zero_reset'),flush=True)
                print('dev',info['dev']['drive'],info['dev']['all'],flush=True)
                name=f"epoch-{epoch+1}-shard-{phase+1}"
                save(m,dest,name,info)
                previous.append(name)
            atomic(dest/'progress.json',json.dumps(info,indent=2,allow_nan=False))
            print('covered',len(seen),windows,steps,flush=True)
    info.update(checkpoints=previous)
    checkpoint=unpack(dest/(previous[-1]+'.pt'))
    last=select(dscheck,torch.arange(16,device='cuda'))
    m.cue.eval()
    before=m.predict_raw(last)
    m.load(checkpoint)
    assert torch.equal(before,m.predict_raw(last)) and torch.isfinite(before).all()
    atomic(dest/'summary.json',json.dumps(info,indent=2,allow_nan=False))
    print('PASS',spec['name'],steps,flush=True)
if __name__=='__main__':main()

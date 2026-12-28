"""Train a single whole-body trajectory flow from demonstrations in all phases."""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,hashlib,read,atomic,allowed,checksum,
    step,score,check_grad,save,select,manifest,unpack)
import numpy as np
from generalist_route_train import Expert,attach,observers,attach_world,training_routes
from generalist_balance_rows import tags,batch_rows
from generalist_trajectory_data import pack,load,VIEWS
@torch.inference_mode()
def evaluate(m,d):
    metrics=score(m,d)
    matcher=(d['context'][:,18:95]==0).all(1)&(d['ix']==0)
    if matcher.any():
        y=select(d,matcher)
        batch=torch.arange(len(y['ix']),device='cuda')
        raw=torch.cat([m.predict_raw(select(y,j)) for j in batch.split(1)])
        code=m.coordinates(raw,y['context'],y['feedback'])
        truth=y['target']
        assert torch.isfinite(code).all()
        assert torch.equal(raw[:,:,21:],code[:,:,21:])
        if not m.spec['warp']:assert torch.equal(raw[:,:,18:21],code[:,:,18:21])
        u=m.representation(code,y['context'],y['feedback'])
        restored=m.coordinates(u,y['context'],y['feedback'])
        assert not torch.backends.cuda.matmul.allow_tf32
        # Diagnose round-trip precision on the identical detached forecasts; no network
        # evaluations or gradient updates take place under the comparison setting.
        try:
            torch.backends.cuda.matmul.allow_tf32=True
            a=m.coordinates(raw,y['context'],y['feedback'])
            b=m.representation(a,y['context'],y['feedback'])
            c=m.coordinates(b,y['context'],y['feedback'])
            fp_err=(restored-code).abs().amax((0,1))
            reduced_err=(c-a).abs().amax((0,1))
            print('pose roundtrip high vs reduced',fp_err.max().item(),reduced_err.max().item(),
                  'largest error indices',fp_err.argmax().item(),reduced_err.argmax().item(),flush=True)
        finally:torch.backends.cuda.matmul.allow_tf32=False
        assert torch.allclose(restored,code,rtol=2.e-6,atol=4.e-6),fp_err.tolist()
        assert torch.allclose(u[:,:,:6],raw[:,:,:6],rtol=2.e-6,atol=1.e-6)
        assert torch.allclose(u[:,:,18:],raw[:,:,18:],rtol=2.e-6,atol=1.e-6)
        zero=y['context'][:,None,:6]
        def mm(x):
            return ((x[:,:1,:6]-zero).reshape(-1,2,3).norm(dim=-1).mean(0)*1000).tolist()
        metrics['zero_reset']=dict(n=len(raw),first_mm=mm(code),target_mm=mm(truth),
            avg_linear=float(code[:,:,18:20].norm(dim=-1).mean()),
            target_linear=float(truth[:,:,18:20].norm(dim=-1).mean()))
    return metrics



def optimizer(m):
    g=[dict(params=m.cue.parameters(),lr=3.e-4,weight_decay=.01),
       dict(params=m.proj.values(),lr=3.e-5,weight_decay=0.)]
    if m.spec['last']:g.append(dict(params=m.block.parameters(),lr=7.e-6,weight_decay=.006))
    if m.spec['positions']:g.append(dict(params=m.h.position_embedding.parameters(),lr=1.e-4,weight_decay=.001))
    opt=torch.optim.AdamW(g,fused=True)
    params=[p for group in opt.param_groups for p in group['params']]
    return opt,params,[group['lr'] for group in opt.param_groups]

@torch.inference_mode()
def checks(m,d):
    report=evaluate(m,d)
    idx=torch.arange(len(d['ix']),device='cuda')
    y=torch.cat([m.predict(select(d,i)) for i in idx.split(32)])
    t=d['target']
    err=(y-t)[:,:,:6].unflatten(-1,(2,3)).norm(dim=3)
    report['horizon_mm']={str(h+1):(err[:,h].mean(0)*1000).tolist() for h in (0,3,15)}
    stationary=t[:,:4,18:21].norm(dim=-1)<1.e-4
    moving=t[:,:4,18:21].norm(dim=-1)>.1
    for name,k in [('stationary',stationary),('moving',moving)]:
        e=(y[:,:4,18:21]-t[:,:4,18:21])[k]
        if e.numel():report[name]=dict(n=len(e),planar_mps=float(e[:,:2].norm(dim=1).mean()),yaw_rps=float(e[:,2].abs().mean()))
    return report

def startup(root):
    assert allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    torch.set_num_threads(3)
    for path,c in spec['files'].items():assert checksum(Path(path))==c,path
    print('GPU',torch.cuda.get_device_name(),spec['name'],flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    m=Expert(spec)
    torch.manual_seed(spec['seed'])
    return spec,dest,m
def main():
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    spec,dest,m=startup(root)
    rows=manifest()
    tag=tags()
    assert set(tag)=={int(r['episode']) for r in rows if r['split']=='train'}
    assert spec['epochs']==1 and spec['balanced'] and spec['batch']==24
    initial=read(VIEWS['approach']/'train/index.json')['episodes']
    matched=torch.as_tensor([r['episode'] for r in initial],device='cuda')
    assert len(matched)==131
    tr=[r for r in rows if r['split']=='train']
    va=[r for r in rows if r['split']=='dev']
    assert len(tr)==802 and len(va)==49
    labels,prior=training_routes(spec['route_type'],tr)
    assert prior==spec['learned_prior']
    labels=labels.cuda()
    opt,params,rates=optimizer(m)
    observer=observers()
    gr=torch.Generator().manual_seed(spec['seed']+29803)
    observed=0;world=0
    dscheck=pack(va,[],dev=True,thin=10)
    # Historical development cache has no world tools. This is a sensor-ablation
    # sanity check only. Real closed-loop tests always include live EEF fields.
    ndev=len(dscheck['ix'])
    dscheck['odometry']=torch.zeros(ndev,50,device='cuda')
    dscheck['has_odo']=torch.zeros(ndev,dtype=torch.bool,device='cuda')
    pre=checks(m,dscheck)
    print('Validated all score paths before training',pre['zero_reset'],flush=True)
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
        seen=[];windows=0;examples=0;pairs=0;edges=0
        for phase,group in enumerate(parts):
            assert allowed(root) and allowed(ROOT)
            before=time.time()
            selected=[tr[j] for j in group]
            ds=pack(selected,spec['views'])
            observed+=attach(ds,selected,spec['files'])
            world+=attach_world(ds,selected)
            ds['route']=labels[ds['episode'].long()]
            assert (ds['route']>=-1).all()
            ds['origin_match']=torch.isin(ds['episode'],matched)
            seen.extend([int(tr[j]['episode']) for j in group])
            windows+=len(ds['ix'])
            v=np.concatenate([tag[int(tr[j]['episode'])] for j in group])
            batches,paired=batch_rows(ds,v,rng,spec['batch'])
            pairs+=int(paired.sum())
            edges+=int((v[batches.flatten().numpy(),3]>=2).sum())
            paired=paired.cuda()
            del ds['origin_match']
            examples+=batches.numel()
            ids=torch.stack([ds['episode'].cpu(),ds['ix'].cpu()],1)
            digest.update(ids[batches.flatten()].long().numpy().tobytes())
            batches=batches.cuda()
            extra=torch.randint(2048,(len(batches),2),generator=gr).cuda()
            print('loaded',epoch,phase,len(ds['ix']),'windows in',round(time.time()-before,2),'s',flush=True)
            m.cue.train()
            running=[]
            for k,idx in enumerate(batches):
                frac=(epoch+(phase+k/len(batches))/len(parts))/epochs
                mult=min(1.,.12+frac/.04)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
                for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
                d=select(ds,idx)
                d['adjacent']=paired[k]
                d['aug']=select(observer,extra[k])
                if steps==0:
                    m.cue.eval()
                    with torch.inference_mode():
                        public={k:d[k] for k in ('vl','image','att','state','context','feedback','odometry','has_odo')}
                        first=m.predict_raw(public)
                        assert torch.equal(first,m.predict_raw(d))
                    m.cue.train()
                r=step(m,d,opt,params)
                if steps==0:
                    check_grad(m)
                    for probe in [m.cue.visual[0],m.cue.location,m.cue.plan[0],m.cue.interaction[-1]]:
                        assert torch.isfinite(probe.weight.grad).all() and probe.weight.grad.abs().max()>0
                    if spec['positions']:assert m.h.position_embedding.weight.grad[:16].abs().max()>0
                    y=d['target']
                    z=m.representation(y,d['context'],d['feedback'])
                    restored=m.coordinates(z,d['context'],d['feedback'])
                    assert torch.allclose(restored,y,rtol=1.e-6,atol=4.e-6)
                    assert m.cue.intent_latent.weight.grad.abs().max()>0
                    grad=m.cue.s[0].weight.grad[:,-50:]
                    assert torch.isfinite(grad).all() and bool(grad.abs().max()>0)==spec['use_world']
                    print('Native gradients and inverse verified',flush=True)
                steps+=1;running.append(r)
                if steps==1 or steps%200==0:
                    assert allowed(root) and allowed(ROOT)
                    print('update',steps,'loss aux norm',torch.stack(running[-100:]).mean(0).tolist(),'elapsed',round(time.time()-start,1),'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
            info=dict(study='fit',name=spec['name'],source=spec['source'],epochs_completed=epoch,shards=len(parts),shards_done=phase+1,
                      step=steps,episodes=len(seen),windows=windows,examples=examples,observer_windows=observed,pairs=pairs,switches=edges,draw=digest.hexdigest(),
                      avg_loss_aux_norm=torch.stack(running).mean(0).tolist(),seconds=round(time.time()-start,1))
            del d,ds,batches,running,paired,v
            torch.cuda.empty_cache()
            if phase==len(parts)-1:
                assert len(set(seen))==802 and windows==spec['windows']
                assert observed==spec['measured_windows'] and world==spec['sensor_windows']
                info.update(public_sensor_queries=world,dev_is_missing_sensors=True)
                assert pairs==12855 and examples==spec['examples'] and edges==spec['switches']
                assert digest.hexdigest()==spec['expected_draw']
                info['epochs_completed']=epoch+1
            if phase in (5,11):
                if phase==11:
                    # Recovery copy is never sent to the simulator or ranked as a completed fit.
                    torch.cuda.synchronize()
                    save(m,dest,'prevalidation',dict(info,study='unverified'))
                info['dev']=checks(m,dscheck)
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

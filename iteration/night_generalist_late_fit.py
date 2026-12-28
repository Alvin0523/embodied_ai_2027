"""Matched generalist continuations. Inference is the original generalist_spatial.Model."""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,atomic,allowed,
    step,check_grad,save,select,manifest,unpack)
from generalist_spatial_train import Expert as Warm,attach,observers
from generalist_late_data import DEST,read,sha,build,compact,cache,matched,LOAD,GAPS
from generalist_late_loss import Auxiliary
from generalist_trajectory_data import pack
from night_generalist_spatial_fit import optimizer,checks

class Learner(Warm):
    def loss(self,d):
        signals=[]
        def capture(module,args):
            signals.append(args[0][:,-16:])
        handle=self.h.action_decoder.register_forward_pre_hook(capture)
        try:
            # Even the inherited V6 training objective cannot see the new labels.
            loss,geometry=super().loss({k:v for k,v in d.items()if k not in (*LOAD,*GAPS)})
        finally:handle.remove()
        assert len(signals)==1 and signals[0].shape==(24,16,1024)
        pred=self.metric(signals[0])
        aux,self.diagnostic=self.metric.fit(pred,d)
        return loss+self.spec['relative_loss']*aux,geometry

def main():
    assert __debug__ and os.environ['ECM_EXPERIMENT']==DEST.name and allowed(DEST) and allowed(ROOT)
    job=os.environ['SLURM_ARRAY_JOB_ID'];role=os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and role.isdigit() and (DEST/'job.id').read_text().strip()==job
    spec=read(DEST/'plan.json')[int(role)]
    assert spec['kind']=='fit' and spec['seed'] in (2519,7193) and spec['relative_loss'] in (0.,.55)
    assert spec['batch']==24 and spec['steps']==1600 and spec['cohort']=='late'
    dest=DEST/job/role
    dest.mkdir(parents=True)
    start=time.time()
    torch.set_num_threads(3)
    for path,digest in spec['files'].items():assert sha(Path(path))==digest,path
    print('GPU',torch.cuda.get_device_name(),spec['name'],flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    old=unpack(Path(spec['warm']))
    assert old['info']['episodes']==802 and old['info']['windows']==366173
    for k,v in old['spec'].items():
        if k not in ['seed','files','name','agreement','examples','expected_draw','switches','measured_windows']:
            assert spec[k]==v,k
    model=Learner(old['spec']);model.load(old);model.spec=spec
    exported=set(old);ctx_keys=set(old['context'])
    del old
    torch.manual_seed(spec['seed'])
    model.metric=Auxiliary().cuda()
    opt,params,rates=optimizer(model)
    extra_params=list(model.metric.parameters())
    opt.add_param_group(dict(params=extra_params,lr=4.e-4,weight_decay=.01))
    params+=extra_params
    rates=[r*spec['multiplier']for r in rates]+[4.e-4]
    meta=build(verify=True)
    indices,receipt=matched(meta,spec['seed'],spec['steps'])
    assert receipt==spec['receipt'] and receipt['draw']==spec['expected_draw'] and receipt['keep_draw']==spec['expected_keep']
    arrangement,reindex=compact(meta,indices)
    batches=reindex.cuda()
    assert arrangement['n']==spec['subset_windows'] and arrangement['measured']==spec['subset_measured']
    ds=cache(arrangement)
    rows=manifest()
    train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    assert len(train)==802 and len(dev)==49
    count=attach(ds,train,spec['files'])
    assert count==spec['subset_measured'] and len(ds['ix'])==spec['subset_windows']
    assert not (ds['motion_mask'].any(1)&~ds['observed'][:,0]).any()
    print('Loaded',len(ds['ix']),receipt,round(time.time()-start,1),flush=True)
    observer=observers();steps=spec['steps']
    rng=torch.Generator().manual_seed(spec['seed']+29803)
    extra=torch.randint(2048,(steps,2),generator=rng).cuda()
    test=pack(dev,[],dev=True,thin=10)
    torch.manual_seed(spec['seed'])
    model.cue.train();runs=[];diag=[]
    for k,idx in enumerate(batches):
        frac=k/steps
        mult=min(1.,.12+frac/.07)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
        for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
        d=select(ds,idx)
        d['adjacent']=torch.tensor(False,device='cuda')
        d['aug']=select(observer,extra[k])
        if k==0:
            model.cue.eval()
            with torch.inference_mode():
                public={name:d[name]for name in ('vl','image','att','state','context','feedback')}
                first=model.predict_raw(public)
                assert torch.equal(first,model.predict_raw(d)) and torch.isfinite(first).all()
            model.cue.train()
        result=step(model,d,opt,params)
        if k==0:
            check_grad(model)
            grad=model.metric.project[-1].weight.grad
            assert grad is not None and torch.isfinite(grad).all()
            if spec['relative_loss']:
                assert grad[:50].abs().max()>0 and grad[50:].abs().max()>0
            else:assert not grad.any()
        runs.append(result);diag.append(model.diagnostic)
        if k==0 or (k+1)%200==0:
            assert allowed(DEST) and allowed(ROOT)
            print('Update',k+1,'loss aux norm',torch.stack(runs[-100:]).mean(0).tolist(),
                'late',torch.stack(diag[-100:]).mean(0).tolist(),'elapsed',round(time.time()-start,1),
                'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
    assert torch.isfinite(torch.stack(diag)).all() and (torch.stack(diag)[:,-3:].sum(0)>0).all()
    info=dict(study='fit',name=spec['name'],source=spec['source'],epochs_completed=1,shards=1,shards_done=1,
        step=steps,episodes=802,windows=len(ds['ix']),examples=steps*24,observer_windows=count,pairs=0,
        switches=int(ds['edge'][batches.flatten()].bool().sum()),warm=spec['warm'],source_windows=366173,
        seconds=round(time.time()-start,1),avg_loss_aux_norm=torch.stack(runs).mean(0).tolist(),
        relative_loss=spec['relative_loss'],diagnostic_names=['total','gap','displacement','jaw','duty','speed','slow','gap_weight','held','near'],
        gap_first_last=[torch.stack(v).mean(0).tolist()for v in (diag[:100],diag[-100:])],**receipt)
    model.cue.eval()
    info['dev']=checks(model,test)
    name='epoch-1-shard-12'
    info['checkpoints']=[name]
    save(model,dest,name,info)
    checkpoint=unpack(dest/(name+'.pt'))
    last=select(test,torch.arange(16,device='cuda'))
    before=model.predict_raw(last)
    model.load(checkpoint)
    assert torch.equal(before,model.predict_raw(last)) and torch.isfinite(before).all()
    assert set(checkpoint)==exported and set(checkpoint['context'])==ctx_keys and 'metric' not in checkpoint
    for file in ('progress.json','summary.json'):atomic(dest/file,json.dumps(info,indent=2,allow_nan=False))
    print('PASS',spec['name'],steps,flush=True)
if __name__=='__main__':main()


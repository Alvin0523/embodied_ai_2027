"""Short matched all-episode updates with measured or perturbed alignment training.
Both branches train on identical public images, masks and sample counts.
"""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,hashlib,read,atomic,allowed,
    checksum,step,check_grad,save,select,manifest,unpack)
from generalist_trajectory_data import pack,load
from generalist_public_train import attach,observers
from generalist_odopublic_train_data import PATH,digest,table
from generalist_opening_starts import BANK,sha
from night_generalist_open_fit import cache,matched
from night_generalist_public_fit import optimizer,checks
from generalist_warpstudy import Bank,ROOT as PAIRS
PIN='a961aa604faf6e6a84fc93b37ea09570100cad600189d5ff0831381a2dbd0628'
def draws(seed,n,count):
    g=torch.Generator().manual_seed(seed+10187)
    return torch.cat([torch.randperm(count,generator=g) for _ in range((n*8-1)//count+1)])[:n*8].reshape(n,8)
def signature(t):return hashlib.sha256(t.numpy().astype('<i8').tobytes()).hexdigest()
def subset_world(ds,rows):
    ep=ds['episode'].cpu();ticks=ds['ix'].cpu()
    x=torch.zeros(len(ep),50);valid=torch.zeros(len(ep),dtype=torch.bool)
    for row in rows:
        assert row['split']=='train'
        i=int(row['episode'])
        if i not in table():continue
        r=table()[i]
        f=PATH/'train'/f'{i:03}.pt'
        assert digest(f)==r['sha256']
        z=load(f)
        assert z['split']==r['split']==row['split'] and z['episode']==i
        assert z['action_hash']==r['action_hash']==row['action_hash']
        order,=torch.where(ep==i)
        assert 0<len(order)<=r['starts']
        j=torch.searchsorted(z['ix'],ticks[order])
        assert torch.equal(z['ix'][j],ticks[order])
        x[order]=z['features'][j];valid[order]=True
    assert torch.isfinite(x).all()
    ds['odometry']=x.to(ds['ix'].device)
    ds['has_odo']=valid.to(ds['ix'].device)
    return int(valid.sum())

def main():
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    assert allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    torch.set_num_threads(3)
    for f,h in spec['files'].items():assert sha(Path(f))==h,f
    print('GPU',torch.cuda.get_device_name(),spec['name'],flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    old=unpack(Path(spec['warm']))
    assert old['info']['episodes']==802 and old['info']['windows']==366173
    assert old['spec']['name']==spec['initial_name'] and old['spec']['use_world']
    assert old['spec']['frame']=='base' and not old['spec']['prior_pos']
    if spec['family']=='public':
        from generalist_public_train import Expert
    else:
        assert spec['family']=='route'
        from generalist_route_train import Expert,training_routes
    m=Expert(old['spec'])
    m.load(old)
    m.spec=spec
    del old
    torch.manual_seed(spec['seed'])
    opt,params,rates=optimizer(m)
    rates=[r*spec['multiplier'] for r in rates]
    rows=manifest()
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='dev']
    assert len(tr)==802 and len(va)==49
    start=time.time()
    ds=cache()
    obs=attach(ds,tr,spec['files'])
    assert subset_world(ds,tr)==len(ds['ix'])
    if spec['family']=='route':
        labels,distribution=training_routes(spec['route_type'],tr)
        assert distribution==spec['learned_prior']
        labels=labels.cuda()
    bank=Bank(device='cuda',index_hash=PIN)
    pair_ids=draws(spec['seed'],spec['steps'],len(bank))
    assert signature(pair_ids)==spec['pair_hash']
    pair_ids=pair_ids.cuda()
    assert obs==spec['subset_measured'] and len(ds['ix'])==spec['subset_windows']
    batches,receipt=matched(ds,spec)
    assert receipt['draw']==spec['expected_draw'] and receipt['keep_draw']==spec['expected_keep']
    print('loaded',len(ds['ix']),receipt['draw'],round(time.time()-start,1),flush=True)
    observer=observers()
    steps=spec['steps']
    gr=torch.Generator().manual_seed(spec['seed']+29803)
    extra=torch.randint(2048,(steps,2),generator=gr).cuda()
    dscheck=pack(va,[],dev=True,thin=10)
    dscheck['odometry']=torch.zeros(len(dscheck['ix']),50,device='cuda')
    dscheck['has_odo']=torch.zeros(len(dscheck['ix']),dtype=torch.bool,device='cuda')
    torch.manual_seed(spec['seed'])
    m.cue.train();runs=[]
    for k,idx in enumerate(batches):
        frac=k/steps
        mult=min(1.,.12+frac/.07)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
        for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
        # Keep every ordinary draw. Add eight matched sensor-only examples
        # across the same noise and zero-noise slots to each paired branch.
        d=select(ds,torch.cat([idx,idx[:8]]))
        d=bank.substitute(d,range(24,32),pair_ids[k],warped=spec['perturbed'])
        if spec['family']=='route':d['route']=labels[d['episode'].long()]
        if k==0:
            assert d['has_odo'].all() and not d['vl'][24:].count_nonzero()
            assert torch.equal(d['feedback'][:,16:19],d['context'][:,95:98])
        d['adjacent']=torch.tensor(False,device='cuda')
        d['aug']=select(observer,extra[k])
        if k==0:
            m.cue.eval()
            with torch.inference_mode():
                public={j:d[j] for j in ('vl','image','att','state','context','feedback','odometry','has_odo')}
                first=m.predict_raw(public)
                assert torch.equal(first,m.predict_raw(d)) and torch.isfinite(first).all()
            m.cue.train()
        r=step(m,d,opt,params)
        if k==0:check_grad(m)
        runs.append(r)
        if k==0 or (k+1)%200==0:
            assert allowed(root) and allowed(ROOT)
            print('update',k+1,'loss aux norm',torch.stack(runs[-100:]).mean(0).tolist(),
                  'elapsed',round(time.time()-start,1),
                  'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
    assert len(runs)==steps
    info=dict(study='fit',name=spec['name'],source=spec['source'],epochs_completed=1,shards=1,shards_done=1,
        step=steps,episodes=802,windows=len(ds['ix']),examples=steps*32,original_examples=steps*24,paired_examples=steps*8,observer_windows=obs,pairs=0,
        switches=int(ds['edge'][batches.flatten()].bool().sum()),warm=spec['warm'],source_windows=366173,
        seconds=round(time.time()-start,1),avg_loss_aux_norm=torch.stack(runs).mean(0).tolist(),
        pair_sha256=spec['pair_hash'],sensor_only_perturbed=spec['perturbed'],**receipt)
    m.cue.eval()
    torch.cuda.synchronize()
    save(m,dest,'prevalidation',dict(info,study='unverified'))
    info['dev']=checks(m,dscheck)
    info['dev_is_missing_sensors']=True
    name='epoch-1-shard-12'
    info['checkpoints']=[name]
    save(m,dest,name,info)
    checkpoint=unpack(dest/(name+'.pt'))
    last=select(dscheck,torch.arange(16,device='cuda'))
    before=m.predict_raw(last)
    m.load(checkpoint)
    assert torch.equal(before,m.predict_raw(last)) and torch.isfinite(before).all()
    assert 'metric' not in checkpoint and not any('metric' in k for k in checkpoint['context'])
    for file in ('progress.json','summary.json'):atomic(dest/file,json.dumps(info,indent=2,allow_nan=False))
    print('PASS',spec['name'],steps,flush=True)
if __name__=='__main__':main()

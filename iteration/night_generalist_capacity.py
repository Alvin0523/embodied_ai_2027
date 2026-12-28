"""A capacity and distribution check, never a submitted policy. Learn all of train 067,
then query in closed loop on the same and a separate validation reset without labels."""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,hashlib,read,atomic,allowed,
    checksum,step,check_grad,save,select,manifest,unpack,score,decode)
import numpy as np
from generalist_trajectory_data import pack,load,files
from generalist_spatial_train import Expert,attach,observers,sha
from night_generalist_spatial_fit import optimizer,checks
R=Path('out/recheck')
WARM=R/'night-generalist-measured/95893/0/epoch-1-shard-12.pt'
EXP=R/'night-generalist-capacity'
def source(e):
    row,=[r for r in manifest() if int(r['episode'])==e]
    assert (e,row['split']) in ((67,'train'),(541,'dev'))
    return row
def preflight():
    assert not (EXP/'job.id').exists()
    EXP.mkdir(exist_ok=True)
    old=read(WARM.parents[2]/'plan.json')[0]
    rec=read(WARM.parent/'summary.json')
    assert rec['episodes']==802 and rec['name']==old['name'] and not old['prior_pos'] and not old['prior_rot']
    f=dict(old['files'])
    for path in [Path('iteration/night_generalist_capacity.py'),WARM,WARM.with_suffix('.json')]:
        f[str(path)]=sha(path)
    views=old['views']
    for row in (source(67),source(541)):
        for _,a,b,_ in files([row],views if row['split']=='train' else [],dev=row['split']=='dev'):
            for file in a,b:f[str(file)]=sha(file)
    steps=1600
    spec=dict(old,name='capacity-067',diagnostic=True,train_episode=67,control_episode=541,seed=2519,
        steps=steps,examples=24*steps,windows=617,files=f,warm=str(WARM),agreement=0.,multiplier=.44)
    for k in ['switches','measured_windows','expected_draw']:spec.pop(k)
    atomic(EXP/'plan.json',json.dumps([spec],indent=2))
    print('Frozen, training data 067 only, development-only 541.',len(f))
@torch.inference_mode()
def measure(m,d,dest,n):
    m.cue.eval()
    order=d['ix'].argsort()
    z=select(d,order)
    code=torch.cat([m.predict({k:z[k][j] for k in ('vl','image','att','state','context','feedback')}) for j in torch.arange(len(order),device='cuda').split(24)])
    assert torch.isfinite(code).all()
    actions=decode(code)
    np.savez(dest/(n+'.npz'),tick=z['ix'].cpu().numpy(),pred=actions.cpu().numpy(),
         truth=decode(z['target']).cpu().numpy(),context=z['context'].cpu().numpy(),feedback=z['feedback'].cpu().numpy())
    s=score(m,d)
    print(n,'L R grip drive err',*[round(s['all'][k],5) for k in ('left_mm','right_mm','grip_error','mean_body_err')],flush=True)
    return s
def main():
    root=R/os.environ['ECM_EXPERIMENT']
    assert root==EXP and allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    torch.set_num_threads(3)
    for f,h in spec['files'].items():assert sha(Path(f))==h,f
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    old=unpack(Path(spec['warm']))
    m=Expert(old['spec']);m.load(old);m.spec=spec
    del old
    opt,params,rates=optimizer(m)
    t=time.time()
    row=source(67)
    ds=pack([row],spec['views'],check=True)
    assert len(ds['ix'])==617 and (ds['episode']==67).all() and attach(ds,[row],spec['files'])==617
    control=pack([source(541)],[],dev=True,check=True)
    assert (control['episode']==541).all()
    obs=observers()
    steps=spec['steps']
    info=dict(study='capacity',name=spec['name'],adaptation_episodes=1,episodes=1,
        all_phases=True,pretrained_episodes=802,train_id=67,control_id=541,windows=len(ds['ix']),eligible=False)
    for tag,d in [('fit',ds),('control',control)]:info['before_'+tag]=measure(m,d,dest,'before-'+tag)
    g=torch.Generator().manual_seed(spec['seed'])
    draws=torch.cat([torch.randperm(len(ds['ix']),generator=g) for _ in range((steps*24-1)//len(ds['ix'])+1)])[:steps*24].reshape(steps,24)
    assert draws.unique().numel()==617
    info['draw_sha256']=hashlib.sha256(draws.numpy().tobytes()).hexdigest()
    extra=torch.randint(2048,(steps,2),generator=g).cuda()
    torch.manual_seed(spec['seed'])
    m.cue.train();runs=[]
    for k,idx in enumerate(draws.cuda()):
        frac=k/steps
        mult=spec['multiplier']*min(1.,.12+frac/.06)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
        for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
        d=select(ds,idx)
        d['adjacent']=torch.tensor(False,device='cuda')
        d['aug']=select(obs,extra[k])
        runs.append(step(m,d,opt,params))
        if k==0:check_grad(m)
        if k==0 or (k+1)%200==0:
            assert allowed(root) and allowed(ROOT)
            print('update',k+1,'loss aux norm',torch.stack(runs[-100:]).mean(0).tolist(),flush=True)
    for tag,d in [('fit',ds),('control',control)]:info['after_'+tag]=measure(m,d,dest,'after-'+tag)
    info.update(updates=steps,examples=steps*24,seconds=time.time()-t)
    save(m,dest,'epoch-1-shard-12',info)
    weights=unpack(dest/'epoch-1-shard-12.pt')
    d=select(ds,torch.arange(16,device='cuda'))
    before=m.predict_raw(d)
    m.load(weights)
    assert torch.equal(before,m.predict_raw(d))
    atomic(dest/'summary.json',json.dumps(info,indent=2,allow_nan=False))
    print('PASS sanity only',flush=True)
if __name__=='__main__':main()

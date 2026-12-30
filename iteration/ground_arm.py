"""Fine-tune the GR00T action encoder and decoder through its native diffusion transformer."""
from ground_visual import *
from ground_native import Native
import time
def vision(seed):
    obj=read(ROOT/'models'/f'vision-{seed}.pt')
    m=Visual().cuda().eval()
    m.load_state_dict(obj['model'])
    return m
def scene(i,m):
    d=read(ROOT/'native'/f'{i:03}.pt')
    sel=d.pop('sel')
    with np.load(file(i)) as f:
        x=torch.tensor(f['images'])[sel].cuda()
        s=torch.tensor(f['state'])[sel]
        y=torch.tensor(f['y'])[sel]
    with torch.no_grad():
        _,_,_,_,ctx=m(scale(x),pose(s).cuda())
    return dict(**d,context=ctx.cpu(),origin=fk(s),y=y)
def fused(items,m):
    rows=[scene(i,m) for i in items]
    return {k:torch.cat([r[k] for r in rows]).cuda() for k in rows[0]}
def adapter():
    return nn.Sequential(nn.Linear(139,256),nn.SiLU(),nn.Linear(256,1536)).cuda()
def condition(d,ad):
    return d['sf'].float()+ad(d['context'].float()).unsqueeze(1)
def velocity_loss(h,d,ad,z):
    b=len(z)
    emb=torch.full((b,),10,dtype=torch.long,device='cuda')
    t=torch.rand((b,1,1),device='cuda')
    noise=torch.randn_like(z)
    # Include deterministic starts, matching the rollout sampler.
    noise[::4]=0;t[::4]=0
    xt=F.pad(noise*(1-t)+z*t,(0,132-z.shape[-1]))
    ts=(t[:,0,0]*h.num_timestep_buckets).long()
    act=h.action_encoder(xt,ts,emb)
    if h.config.add_pos_embed:act=act+h.position_embedding(torch.arange(16,device='cuda'))[None]
    state=condition(d,ad)
    inputs=dict(hidden_states=torch.cat([state,act],1),encoder_hidden_states=d['vl'].float(),timestep=ts)
    if h.config.use_alternate_vl_dit:
        inputs.update(image_mask=d['image'],backbone_attention_mask=d['att'])
    pred=h.action_decoder(h.model(**inputs),emb)[:,-16:,:18].float()
    return F.mse_loss(pred,z-noise)
def restore(native,seed):
    ck=read(ROOT/'models'/f'arm-{seed}.pt')
    h=native.h
    with torch.no_grad():
        for name,w in ck['heads'].items():
            p=h.get_parameter(name)
            p[10].copy_(w)
    ad=adapter();ad.load_state_dict(ck['adapter']);ad.eval()
    return ad,ck['mean'].cuda(),ck['std'].cuda(),ck['mode']
def select(d,j):return {k:v[j] for k,v in d.items()}
@torch.no_grad()
def evaluate(native,d,ad,mu,sd,mode):
    from geometry import metrics
    seq=[]
    for j in torch.arange(len(d['y']),device='cuda').split(16):
        q=select(d,j)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=native.infer(q,condition(q,ad))
        seq.append(decode(F.pad(z.float()*sd+mu,(0,6)),q['origin'],mode))
    pred=torch.cat(seq)
    v=metrics(pred,d['y'])
    delta=encode(d['y'],d['origin'],'relative6')[...,:6]
    hold=1000*delta.reshape(-1,2,3).norm(dim=-1).mean()
    return dict(mean_mm=v['mean_mm'],deg=v['deg'],p90_mm=v['p90_mm'],hold_mm=float(hold))
def fit(seed):
    deadline=time.time()+900
    def cached(split,n):return [i for i in ids(split)[:n] if (ROOT/'native'/f'{i:03}.pt').exists()]
    while not (ROOT/'models'/f'vision-{seed}.ready').exists() or len(cached('train',96))<48:
        if time.time()>deadline:raise RuntimeError('Missing upstream data')
        time.sleep(5)
    native=Native()
    h=native.h
    m=vision(seed)
    torch.manual_seed(seed)
    trainids=cached('train',96);devids=cached('dev',8)
    assert len(devids)>=6
    print('Loading',len(trainids),'train and',len(devids),'dev')
    train=fused(trainids,m);dev=fused(devids,m)
    mode='relative6'
    z=encode(train['y'],train['origin'],mode)[:,:,:18]
    mu=z.mean((0,1));sd=z.std((0,1)).clamp_min(.005)
    z=((z-mu)/sd).clamp(-6,6)
    ad=adapter()
    # Optimize only GalBot row 10. Use hooks to avoid updating unrelated embodiments.
    params=[]
    for name,p in h.named_parameters():
        if name.startswith(('action_encoder.','action_decoder.')) and name.endswith(('.W','.b')):
            p.requires_grad_(True)
            params.append(p)
    assert len(params)==10,len(params)
    opt=torch.optim.AdamW([dict(params=params,lr=4e-5,weight_decay=0.),dict(params=ad.parameters(),lr=3e-4)],fused=True)
    steps=int(os.environ.get('GV_STEPS','2200'))
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,[4e-5,3e-4],total_steps=steps,pct_start=.07)
    best=float('inf')
    print('Begin native flow',z.shape,train['vl'].shape)
    for step in range(1,steps+1):
        j=torch.randint(len(z),(12,),device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=velocity_loss(h,select(train,j),ad,z[j])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params+list(ad.parameters()),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if step==1 or step%100==0: print('Step',step,'loss',float(loss),flush=True)
        if step in (100,400,1000,1600,steps):
            v=evaluate(native,dev,ad,mu,sd,mode)
            cost=v['mean_mm']+.7*v['deg']
            print('Validation',step,v,flush=True)
            if cost<best:
                best=cost
                heads={name:p.detach()[10].cpu().clone() for name,p in h.named_parameters() if p.requires_grad}
                save(dict(heads=heads,adapter=ad.state_dict(),mean=mu,std=sd,mode=mode,seed=seed,step=step,dev=v,
                          train=trainids,validation=devids),ROOT/'models'/f'arm-{seed}.pt')
    (ROOT/'models'/f'arm-{seed}.ready').write_text(str(best))
if __name__=='__main__':fit(int(sys.argv[1]))

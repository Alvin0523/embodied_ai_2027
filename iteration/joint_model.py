"""Native whole-body GR00T action expert adaptation, two matched seeds. Keep the visual backbone frozen."""
from joint_features import *
from live_model import torchload,atomic,wheels,base,encode,decode,fk,nn,F
import time
def cfg(i):return ['projection','lastblock'][i%2],[27,42][i//2]
def feedback(o,prev,reset):
 pos=o[:,0,:,:3,3].flatten(1)
 delta=(prev[:,[0,1,2,7,8,9]]-pos)/.05
 delta[reset]=0.
 return torch.cat((pos,o[:,0,:,:2,:3].flatten(1),delta.clamp(-4,4)),1)
def data(pool,rows=None):
 if rows is None:
    paths=[J/'features'/('%03d.pt'%int(r['episode'])) for r in entries() if r['pool']==pool]
    assert len(paths)==(96 if pool=='pilot96' else 49)
 else:
    assert pool=='transfer' and all(r['split']=='train' for r in rows)
    paths=[J/'features'/('%03d.pt'%int(r['episode'])) for r in rows]
 chunks=[]
 for p in paths:
    d=torchload(p)
    assert int(d['episode'][0])==int(p.stem)
    if pool=='dev':
        # Identical deterministic subsampling for intermediate validation.
        idx=torch.arange(len(d['ix']))
        ix=(idx%7==0)|(d['offset'].abs()<=16)
        d={k:v[ix] for k,v in d.items()}
    d['origin']=fk(d['raw']); d['ctx']=feedback(d['origin'],d['prev'],d['ix']==0)
    d.pop('raw');d.pop('prev')
    chunks.append(d)
 ret={k:torch.cat([d[k] for d in chunks]).cuda() for k in chunks[0]}
 print('loaded',pool,len(paths),len(ret['ix']),flush=True)
 return ret
def select(d,j):return {k:x[j] for k,x in d.items()}
def adapter():return nn.Sequential(nn.Linear(24,192),nn.SiLU(),nn.Linear(192,1536)).cuda()
def state(h,d,ad,emb):
 return h.state_encoder(d['state'][:,None].float(),emb)+ad(d['ctx'])[:,None]
def loss(h,ad,d,z,noise,t,emb,moving_weight=False,focus_grip=False):
 xt=F.pad((1-t)*noise+t*z,(0,108))
 step=(t[:,0,0]*h.num_timestep_buckets).long()
 a=h.action_encoder(xt,step,emb)
 if h.config.add_pos_embed:a=a+h.position_embedding(torch.arange(16,device='cuda'))[None]
 b=state(h,d,ad,emb)
 args=dict(hidden_states=torch.cat([b,a],1),encoder_hidden_states=d['vl'].float(),timestep=step)
 if h.config.use_alternate_vl_dit:
    args.update(image_mask=d['image'],backbone_attention_mask=d['att'])
 v=h.action_decoder(h.model(**args),emb)[:,-16:,:24].float()
 diff=(v-(z-noise)).square()
 if moving_weight:
    # Emphasize the executable prefix at the zero-noise start used by deployment.
    # Balance moving examples with the much more frequent stopped commands.
    # Same 12 examples, first 4 predicted actions and 3 deterministic anchors per batch.
    err=diff[::4,:4]
    moving=(z[::4,:4,23]<0).float()
    drive=err[:,:,18:21].mean(-1)+err[:,:,23]
    extra=((.30+1.70*moving)*drive).mean()
 else:extra=0.
 if focus_grip:
    # The sampler starts from zero. Supervise the executed right-grip commands
    # immediately before and after the first sustained close with equal sign cost.
    near=(d['offset'][::4].abs()<=32).float()
    extra=extra+2.*(near[:,None]*diff[::4,:4,22]).mean()
 return extra+diff[:,:,:6].mean()+diff[:,:,6:18].mean()+diff[:,:,18:21].mean()+diff[:,:,21:].mean()
def target(y,o):
 return torch.cat([encode(y,o,'absolute6')[:,:,:18],base(y),(y[:,:,14:16]<0).float()*2-1,(base(y).norm(dim=-1,keepdim=True)<.02).float()*2-1],-1)
@torch.no_grad()
def predict(h,ad,d,stats):
 emb=torch.full((len(d['state']),),10,device='cuda',dtype=torch.long)
 with torch.autocast('cuda',dtype=torch.bfloat16):
    sf=state(h,d,ad,emb)
    z=h.get_action_with_features(d['vl'].float(),sf,emb,SimpleNamespace(backbone_attention_mask=d['att'],image_mask=d['image']),{},noise=torch.zeros(len(emb),16,132,device='cuda')).action_pred[:,:,:24].float()
 z=z*stats['sd']+stats['mu']
 raw=z[:,:,:6].clone()
 z[:,:,:6]=raw.clamp(stats['lo'],stats['hi'])
 g=torch.where(z[:,:,21:23]>0,-1.,1.)
 v=torch.where(z[:,:,23:]>0,0.,z[:,:,18:21]).clamp(-2,2)
 return decode(torch.cat([z[:,:,:18],g,wheels(v)],-1),d['origin'],'absolute6'),raw
@torch.no_grad()
def metrics(h,ad,d,stats):
 preds=[];raw=[]
 for j in torch.arange(len(d['y']),device='cuda').split(12):
    a,r=predict(h,ad,select(d,j),stats)
    preds.append(a);raw.append(r)
 p=torch.cat(preds);r=torch.cat(raw)
 assert torch.isfinite(p).all()
 q=p[:,:4];y=d['y'][:,:4]
 out={}
 for name,idx in [('all',d['ix']>=0),('initial',d['ix']<=350),('grasp',d['offset'].abs()<=16)]:
    x=q[idx];t=y[idx]
    out[name]=dict(right_mm=float((x[:,:,7:10]-t[:,:,7:10]).norm(dim=-1).mean()*1000),base_error=float((base(x)-base(t)).norm(dim=-1).mean()),close_rate=float((x[:,:,15]<0).float().mean()),label_rate=float((t[:,:,15]<0).float().mean()),limited=float(((r[idx,:4]-x[:,:,[0,1,2,7,8,9]]).abs()>1e-5).any(2).float().mean()))
 return out
def setup(h,mode):
 proj={}
 for k,p in h.named_parameters():
    if k.startswith(('action_encoder.','action_decoder.','state_encoder.')) and k.endswith(('.W','.b')):
        p.requires_grad_(True)
        proj[k]=p
 assert len(proj)==14,len(proj)
 with torch.no_grad():
    # Mask unused action coordinates at output for every integration step.
    h.action_decoder.layer2.W[10,:,24:].zero_()
    h.action_decoder.layer2.b[10,24:].zero_()
 block=h.model.transformer_blocks[-1]
 if mode=='lastblock':block.requires_grad_(True)
 return proj,block
def fit(i,*,moving_weight=False,output=J):
 mode,seed=cfg(i)
 m=Whole();h=m.h
 torch.manual_seed(seed)
 proj,block=setup(h,mode)
 ad=adapter()
 train=data('pilot96');dev=data('dev')
 assert not torch.isin(train['episode'].unique(),dev['episode'].unique()).any()
 z=target(train['y'],train['origin'])
 stats=dict(mu=z.mean((0,1)),sd=z.std((0,1)).clamp_min(.005),lo=z[:,:,:6].amin((0,1)),hi=z[:,:,:6].amax((0,1)))
 stats['mu'][21:]=0.;stats['sd'][21:]=1.
 z=((z-stats['mu'])/stats['sd']).clamp(-7,7)
 params=[dict(params=list(proj.values()),weight_decay=0.),dict(params=list(ad.parameters()))]
 lr=[5e-5,.0003]
 if mode=='lastblock':
    params.append(dict(params=list(block.parameters())));lr.append(8e-6)
 opt=torch.optim.AdamW(params,lr=lr[0],fused=True)
 steps=3000
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=.08)
 weights=1.+(train['offset'].abs()<48).float()+.5*(train['ix']<350).float()
 idx=torch.multinomial(weights.cpu(),steps*12,replacement=True,generator=torch.Generator().manual_seed(seed)).reshape(steps,12)
 sha=hashlib.sha256(idx.numpy().tobytes()).hexdigest();idx=idx.cuda()
 emb=torch.full((12,),10,device='cuda',dtype=torch.long)
 params=[p for p in list(h.parameters())+list(ad.parameters()) if p.requires_grad]
 print(mode,seed,sha,'parameters',sum(p.numel() for p in params),flush=True)
 start=time.time()
 for n,j in enumerate(idx,1):
    d=select(train,j);t=torch.rand(12,1,1,device='cuda');eps=torch.randn_like(z[j])
    eps[::4]=0;t[::4]=0
    with torch.autocast('cuda',dtype=torch.bfloat16):value=loss(h,ad,d,z[j],eps,t,emb,moving_weight)
    opt.zero_grad(set_to_none=True);value.backward()
    if n==1:
        for prefix in ['action_encoder','state_encoder','action_decoder']:
            assert any(p.grad is not None and p.grad[10].abs().max()>0 for k,p in proj.items() if k.startswith(prefix))
        if mode=='lastblock':assert any(p.grad is not None and p.grad.abs().max()>0 for p in block.parameters())
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step();sch.step()
    if n==1 or n%200==0:print('step',n,'loss',value.item(),'elapsed',round(time.time()-start,2),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    if n in (1000,3000):
        val=metrics(h,ad,dev,stats)
        print('validation',n,val,flush=True)
        path=output/'models'/f'{i}-{n}.pt'
        info=dict(mode=mode,seed=seed,draw_hash=sha,step=n,dev=val)
        if moving_weight:
            peer=json.loads((J/'models'/f'{i}-{n}.json').read_text())
            assert (peer['draw_hash'],peer['mode'],peer['seed'])==(sha,mode,seed)
            info['objective']='drive'
        payload=dict(info=info,heads={k:p[10].detach().cpu() for k,p in proj.items()},stats=stats,adapter=ad.state_dict())
        if mode=='lastblock':payload.update(block=block.state_dict())
        torch.save(payload,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
        atomic(path.with_suffix('.json'),info)
 print('PASS')
if __name__=='__main__':fit(int(sys.argv[1]))

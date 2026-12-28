"""Train one observation-to-action flow for every phase of every included episode."""
from pathlib import Path
import json,math,time,hashlib,torch,os,random,sys
from generalist_data import D,J,ROOT,manifest
from generalist_model import Expert,unpack
from night_start import allowed,checksum
from confirm_watch import atomic,read
from generalist_codec import decode
import numpy as np

def pack(ms,dev=False,thin=1):
    # Sequential mmap copies avoid replicating the VLM cache in host RAM.
    lengths=[]
    for m in ms:
        i=int(m['episode'])
        assert m['split']==('dev' if dev else 'train')
        f=torch.load(D/f'{i:03d}.pt',weights_only=True,mmap=True,map_location='cpu')
        lengths.append(len(f['ix'][::thin]))
    total=sum(lengths)
    out={}
    n=0
    for m,b in zip(ms,lengths):
        i=int(m['episode'])
        v=torch.load(J/f'{i:03d}.pt',weights_only=True,mmap=True,map_location='cpu')
        meta=torch.load(D/f'{i:03d}.pt',weights_only=True,mmap=True,map_location='cpu')
        assert torch.equal(meta['ix'],v['ix']) and torch.equal(meta['episode'],v['episode']) and (meta['dev']==dev).all()
        assert (v['image'].sum(1)==192).all()
        for key in ['vl','att','image','state','context','target','edge','future','valid','episode','ix']:
            x=(meta if key in meta else v)[key][::thin]
            if key not in out:out[key]=torch.empty((total,*x.shape[1:]),device='cuda',dtype=x.dtype)
            out[key][n:n+b].copy_(x)
        n+=b
    assert total==n
    return out

def select(data,j):return {k:v[j] for k,v in data.items()}

def optimizer(m):
    groups=[dict(params=m.cue.parameters(),lr=3.e-4,weight_decay=.01),
            dict(params=m.proj.values(),lr=3.e-5,weight_decay=0.)]
    if m.spec['last']:groups.append(dict(params=m.block.parameters(),lr=7.e-6,weight_decay=.006))
    opt=torch.optim.AdamW(groups,fused=True)
    params=[p for g in opt.param_groups for p in g['params']]
    return opt,params,[g['lr'] for g in opt.param_groups]

def step(m,d,opt,params):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,aux=m.loss(d)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack([loss.detach(),aux,norm.float()])

def check_grad(m):
    for group in ['action_encoder','action_decoder','state_encoder']:
        assert any(p.grad!=None and p.grad[10].abs().max()>0 for k,p in m.proj.items() if k.startswith(group))
    if m.spec['last']:assert any(p.grad!=None and p.grad.abs().max()>0 for p in m.block.parameters())
    assert m.cue.code.weight.grad.abs().max()>0
    if m.spec['future']>0:assert m.cue.aux.weight.grad.abs().max()>0

@torch.inference_mode()
def score(m,d):
    m.cue.eval()
    code=torch.cat([m.predict(select(d,j)) for j in torch.arange(len(d['ix']),device='cuda').split(32)])
    assert torch.isfinite(code).all()
    y=d['target']
    act=decode(code)
    assert torch.isfinite(act).all()
    metrics={}
    for label,k in [('all',d['ix']>=0),('start',d['ix']==0),('drive',d['ix']<=160),('transition',d['edge']),('later',d['ix']>=1000)]:
        if not k.any():continue
        a,b=code[k,:4],y[k,:4]
        err=a-b
        mm=err[:,:,:6].reshape(-1,2,3).norm(dim=-1).mean(0)*1000
        hits=(a[:,:,21:23]>0)==(b[:,:,21:23]>0)
        stats=dict(n=len(a),left_mm=float(mm[0]),right_mm=float(mm[1]),
            mean_body_err=float(err[:,:,18:21].norm(dim=2).mean()),
            grip_error=float((~hits).float().mean()),right_closed=float((a[:,:,22]>0).float().mean()),
            right_target=float((b[:,:,22]>0).float().mean()),left_closed=float((a[:,:,21]>0).float().mean()),
            left_target=float((b[:,:,21]>0).float().mean()),rotation_err=float(err[:,:,6:18].abs().mean()))
        metrics[label]=stats
    return metrics

def save(m,dest,path,info):
    f=dest/f'{path}.pt'
    assert not f.exists()
    payload=m.export()
    payload.update(info=info)
    torch.save(payload,f.with_suffix('.tmp'))
    f.with_suffix('.tmp').replace(f)
    atomic(f.with_suffix('.json'),json.dumps(info,indent=2,allow_nan=False))
    print('ready checkpoint',f,flush=True)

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

def smoke(root):
    spec,dest,m=startup(root)
    pack1=pack([r for r in manifest() if r['split']=='train'][:3])
    d=select(pack1,torch.arange(24,device='cuda'))
    opt,params,rates=optimizer(m)
    first=m.predict(d)
    m.cue.train()
    for i in range(10):
        stats=step(m,d,opt,params)
        if not i:check_grad(m)
        print('selftest',i,stats.tolist(),flush=True)
    m.cue.eval()
    measured=m.predict(d)
    assert not torch.equal(measured,first) and torch.isfinite(measured).all()
    assert measured.shape==(24,16,24)
    info=dict(study='fit',role='gradient-smoke',steps=10,loss=stats.tolist(),peak_GB=torch.cuda.max_memory_allocated()/1.e9)
    save(m,dest,'smoke',info)
    m.load(unpack(dest/'smoke.pt'))
    assert torch.allclose(measured,m.predict(d),atol=1.e-5)
    atomic(dest/'summary.json',json.dumps(info,indent=2))
    print('Verified native gradients, finite motions and reload',info)


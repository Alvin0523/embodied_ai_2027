"""Episode-held-out CPU diagnosis of the information in frozen GR00T features.

Only visual tokens and past/current public measurements are predictors.
Targets are held out by episode. No fitted probe enters the controller.
"""
import csv,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import layer_norm
from generalist_codec_audit import save,ROOT
from generalist_data import J,D
T=D.parent/'tracks-v1'
IX=torch.tensor([0,24,72,120,144])
TARGETS={'remaining160_xy':(0,2,1000.),'remaining160_yaw':(2,3,180/math.pi),
         'remaining_grip_xy':(3,5,1000.),'remaining_grip_yaw':(5,6,180/math.pi),
         'next48_xy':(6,8,1000.),'next48_left_motion':(8,11,1000.),'next48_right_motion':(11,14,1000.),
         'next48_left_anchor':(14,17,1000.),'next48_right_anchor':(17,20,1000.)}
def read(path):return torch.load(path,mmap=True,weights_only=True,map_location='cpu')
def remaining(feedback,tick,g):
    v=feedback[1:g+1,16:19].double()
    theta=torch.cat([torch.zeros(1),v[:,2].cumsum(0)/50])
    h=theta[:-1]+.375*v[:,2]/50
    c,s=h.cos(),h.sin()
    step=torch.stack([c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]],1)/50
    pos=torch.cat((torch.zeros(1,2),step.cumsum(0)))
    delta=pos[g]-pos[tick]
    c,s=theta[tick].cos(),theta[tick].sin()
    return torch.stack([c*delta[:,0]+s*delta[:,1],c*delta[:,1]-s*delta[:,0],theta[g]-theta[tick]],1)

def source(row,P,times=None):
    ep=int(row['episode'])
    dev=row['split']=='dev'
    assert row['split'] in ('train','dev')
    d=read(D/f'{ep:03}.pt');v=read(J/f'{ep:03}.pt')
    m=read(T/row['split']/f'{ep:03}.pt')
    assert m['split']==row['split'] and m['episode']==ep and m['action_hash']==row['action_hash']
    assert (d['dev']==dev).all() and torch.equal(d['ix'],v['ix'])
    assert m['leads']==(4,16,48)
    zero=not d['context'][0,18:95].any()
    tick=(IX if zero else IX[:1]) if times is None else times
    idx=torch.searchsorted(d['ix'],tick)
    assert torch.equal(d['ix'][idx],tick) and m['mask'][tick].all()
    feedback=m['feedback']
    change=np.flatnonzero(np.diff(np.r_[False,feedback[1:,15].numpy()<0,False])).reshape(-1,2)
    g=next(int(c) for c,e in change if e-c>=30)
    assert g>int(tick[-1])
    ctx=d['context'][idx].clone()
    state=v['state'][idx,:77].clone()
    motion=m['world'][tick,2].clone()
    cmd=remaining(feedback,tick,160)
    grip=remaining(feedback,tick,g)
    y=torch.cat((cmd,grip,motion[:,6:8],motion[:,:6],motion[:,:6]+ctx[:,:6]),1)
    x=ctx.view(len(tick),5,98)
    exclude=torch.cat((x[:,:,:24],x[:,:,64:]),2).flatten(1)
    raw=torch.cat((state,ctx),1)
    image=v['image'][idx]
    assert (image.sum(1)==192).all()
    vt=v['vl'][idx][image].reshape(len(tick),3,8,8,2048).float()
    def norm(z):return layer_norm(z,(2048,)).flatten(1)
    quadrants=vt.reshape(len(tick),3,2,4,2,4,2048).mean((3,5))
    pooled=vt.mean((2,3))
    projected=layer_norm(vt[:,0],(2048,))@P
    def spatial(n):
        return projected.reshape(len(tick),n,8//n,n,8//n,-1).mean((2,4)).flatten(1)
    features=dict(state=raw,state_clean=exclude,head_mean=norm(pooled[:,0]),wrist_mean=norm(pooled[:,1:]),
            all_mean=norm(pooled),head_2x2=norm(quadrants[:,0]),all_2x2=norm(quadrants),
            head_1x1_proj=spatial(1),head_2x2_proj=spatial(2),head_4x4_proj=spatial(4),head_8x8_proj=spatial(8))
    return dict(episode=torch.full_like(tick,ep),dev=torch.full_like(tick,dev,dtype=torch.bool),
                zero=torch.full_like(tick,zero,dtype=torch.bool),tick=tick,closure=torch.full_like(tick,g),y=y,**features)
def rows():
    start=time.monotonic()
    with Path('out/anchor-check/manifest.csv').open() as f:
        eligible=[r for r in csv.DictReader(f) if r['split'] in ('train','dev')]
    assert len(eligible)==851 and len({r['action_hash'] for r in eligible})==851
    data=[]
    P=torch.randn(2048,64,generator=torch.Generator().manual_seed(1743))/8
    for j,r in enumerate(eligible):
        data.append(source(r,P))
        if j%100==0:print('VL',j,'seconds',round(time.monotonic()-start,1),flush=True)
    return {k:torch.cat([d[k] for d in data],0) for k in data[0]}

if __name__=='__main__' and sys.argv[1:]==['--cache']:
    torch.set_num_threads(1)
    d=rows()
    assert len(d['y'])==1391
    torch.save(d,ROOT/'visual-probe.tmp')
    (ROOT/'visual-probe.tmp').replace(ROOT/'visual-probe.pt')
    print('PASS',len(d['y']),int(d['closure'].min()))

def splits(d,mode):
    ep=d['episode'];dev=d['dev'];zero=d['zero'];tick=d['tick']
    if mode=='all_reset_dev':
        yield (tick==0)&(~dev),(tick==0)&dev
    elif mode.startswith('matched_'):
        good=zero if 'early' in mode else zero&(tick==0)
        if mode.endswith('dev'):
            yield good&(~dev),good&dev
        else:
            episodes=ep[good&(~dev)].unique()
            assert len(episodes)==131
            order=episodes[torch.randperm(len(episodes),generator=torch.Generator().manual_seed(1729))]
            for k in range(5):
                test=torch.isin(ep,order[k::5])
                yield good&(~dev)&(~test),good&(~dev)&test
    else:raise ValueError(mode)

def normalized(K,tr,te):
    k=K[tr][:,tr]
    cross=K[te][:,tr]
    cm=k.mean(0,keepdim=True)
    k=k-k.mean(1,keepdim=True)-cm+cm.mean()
    cross=cross-cross.mean(1,keepdim=True)-cm+cm.mean()
    scale=float(k.diagonal().mean())
    if scale<1.e-10:return torch.zeros_like(k),torch.zeros_like(cross)
    return k/scale,cross/scale

def solve(d,kernels,mode,ridge=.1):
    predictions=[];targets=[];episodes=[]
    for tr,te in splits(d,mode):
        assert not torch.isin(d['episode'][tr],d['episode'][te]).any()
        assert not d['dev'][tr].any()
        y=d['y'][tr].double();z=d['y'][te].double()
        train_average=y.mean(0)
        rhs=y-train_average
        pred={'mean':train_average.expand_as(z)}
        parts={key:normalized(K,tr,te) for key,K in kernels.items()}
        for key in ['head_mean','head_2x2','all_2x2','head_4x4_proj','head_8x8_proj']:
            parts['state_clean+'+key]=tuple((a+b)*.5 for a,b in zip(parts['state_clean'],parts[key]))
        for key,(kt,kv) in parts.items():
            gram=kt+ridge*torch.eye(len(y),dtype=kt.dtype)
            fit=torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
            pred[key]=kv@fit+train_average
        predictions.append(pred);targets.append(z);episodes.append(d['episode'][te])
    y=torch.cat(targets)
    ep=torch.cat(episodes)
    names=list(predictions[0])
    pred=torch.stack([torch.cat([v[k] for v in predictions]) for k in names])
    assert torch.isfinite(pred).all()
    output={name:{} for name in names}
    for label,(start,end,scale) in TARGETS.items():
        error=(pred[:,:,start:end]-y[None,:,start:end]).norm(dim=-1)*scale
        count=len(ep.unique())
        each=error.reshape(len(names),count,-1).mean(2)
        # Each evaluation episode has the same number of ticks in a given mode.
        assert (ep.reshape(count,-1).diff(1)==0).all()
        for j,name in enumerate(names):
            sse=error[j].square().sum()
            ref=error[0].square().sum()
            output[name][label]=dict(mae=float(error[j].mean()),r2=float(1-sse/ref) if ref>0 else None,
                                     wins_vs_state=int((each[j]<each[names.index('state_clean')]).sum()))
    ret=dict(episodes=len(ep.unique()),n=len(y),metrics=output)
    print(mode,len(ep.unique()),len(y),'MAE mm / R2 vs mean for rem160, remgrip, next48xy, next48L, next48R',flush=True)
    for key in ['mean','state','state_clean','head_mean','all_mean','head_2x2','all_2x2','head_8x8_proj','state_clean+head_2x2','state_clean+all_2x2','state_clean+head_8x8_proj']:
        print(key,' '.join(f"{output[key][label]['mae']:.1f}/{output[key][label]['r2']:.2f}" for label in
              ['remaining160_xy','remaining_grip_xy','next48_xy','next48_left_motion','next48_right_motion']),flush=True)
    return ret

def run():
    torch.set_num_threads(1)
    d=read(ROOT/'visual-probe.pt')
    assert (d['episode'][d['zero']&~d['dev']].unique().numel(),d['episode'][d['zero']&d['dev']].unique().numel())==(131,4)
    keys=[k for k in d if k not in ('episode','tick','dev','zero','closure','y')]
    print('Kernels',keys,flush=True)
    kernels={}
    for k in keys:
        x=d[k].double()
        kernels[k]=x@x.T
        assert torch.isfinite(kernels[k]).all()
    modes=['matched_reset_oof','matched_early_oof','matched_reset_dev','matched_early_dev','all_reset_dev']
    out={name:solve(d,kernels,name) for name in modes}
    save('visual-probe.json',dict(method='Linear ridge .10 after fold-specific kernel centering and unit mean diagonal. Native 2x2 and mean visual features use per-pooled-token layer norm. Projected spatial variants use fixed Gaussian 2048x64 after token normalization. Additive visual/state kernels have equal weights. No elapsed or episode inputs. Entire episodes held out.',targets=TARGETS,results=out))
if __name__=='__main__' and not sys.argv[1:]:run()

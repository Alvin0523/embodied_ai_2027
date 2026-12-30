"""Fine-tune the spatial head twice using the same demonstration batches.
Only the second arm receives a paired-render agreement loss. The backbone remains frozen.
"""
import gc, json, os, sys
from collections import Counter
from pathlib import Path
import cv2, torch
from torch import nn
import torch.nn.functional as F
from landing_model import L, Landing, cfg, point_features
from night_style_data import D, encode, read
from live_model import wheels

def network(k,dev):
    z=torch.load(L/'models'/f'land-fusion-{k}.pt',weights_only=True,map_location='cpu')
    assert z['info']['config']==cfg(k) and not cfg(k)['relative'] and cfg(k)['inject']
    net=Landing(True)
    net.load_state_dict(z['net'])
    return net.to(dev),z

def demo_data(z,dev):
    d=torch.load(L/'combined.pt',weights_only=True,map_location='cpu')
    tr=torch.where(~d['dev'])[0]
    va=torch.where(d['dev'])[0]
    ep=d['episode']
    assert ep[tr].unique().numel()==802 and ep[va].unique().numel()==49 and not torch.isin(ep[va],ep[tr]).any()
    x=torch.cat([d['vis'],d['arm'],d['body']],1)
    a=d['target'].reshape(len(x),4,4,23).mean(2)
    y=a[:,:,:21]
    assert torch.allclose(x[tr].mean(0),z['mx'],atol=1.e-5) and torch.allclose(y[tr].mean((0,1)),z['my'],atol=1.e-5)
    target=(y-z['my'])/z['sy']
    flags=torch.cat([(a[:,:,21:]<0).float(),(a[:,:,18:21].norm(dim=2,keepdim=True)<.02).float()],2)
    p,vis=point_features(d['points'])
    key=ep*10000+d['ix']
    assert (key[1:]>key[:-1]).all()
    j=torch.searchsorted(key,key+36).clamp_max(len(x)-1)
    valid=(key[j]==key+36)
    future=torch.cat([d['body'][j,:3]-d['body'][:,:3],a[j,0,:6]-d['arm']],1)
    scale=future[tr[valid[tr]]].std(0).clamp_min(.035)
    future[~valid]=0
    aim=torch.cat([future/scale,d['up'][:,None]],1)
    data=dict(x=((x-z['mx'])/z['sx']).clamp(-5,5),im=d['images'],target=target,flags=flags,p=p,vis=vis,aim=aim,valid=valid.float(),
              tr=tr,va=va,ix=d['ix'],sy=z['sy'],my=z['my'])
    return {k:v.to(dev) for k,v in data.items()}

def pair_data(z,dev):
    rows=read(D/'pairs.json')
    allx=[]
    for i,r in enumerate(rows):
        cached=torch.load(D/f'cached-{i:02d}.pt',weights_only=True,map_location='cpu')
        assert cached['spec']==r and torch.equal(cached['t'],torch.arange(0,360,12))
        assert torch.equal(cached['x'][0,:,384:],cached['x'][1,:,384:])
        allx.append(cached)
    x,im,marks=[torch.cat([c[k] for c in allx],1) for k in ['x','im','p']]
    p=point_features(marks.flatten(0,1))[0].reshape_as(marks)
    scene=torch.tensor([r['scene'] for r in rows]).repeat_interleave(30)
    held=torch.tensor([r['held'] for r in rows]).repeat_interleave(30)
    va=torch.where(held)[0]
    tr=torch.where(~held)[0]
    assert not torch.isin(scene[va],scene[tr]).any()
    counts=Counter(scene[tr].tolist())
    weight=torch.tensor([1./counts[s] for s in scene[tr].tolist()])
    data=dict(x=((x-z['mx'])/z['sx']).clamp(-5,5),im=im,p=p,scene=scene,tr=tr,va=va,weight=weight)
    return {k:v.to(dev) for k,v in data.items()}

def supervise(m,d,b):
    m.train()
    im=d['im'][b].float()/127.5-1
    im=im*(1+.045*torch.randn_like(im[:,:,:1,:1]))
    x=d['x'][b];x[:,384:]+=torch.randn_like(x[:,384:])*.08
    pts=d['p'][b]*(torch.rand_like(x[:,:1])>.18)
    pred,route,marks=m(im,x,pts)
    er=F.smooth_l1_loss(pred[:,:,:21],d['target'][b],reduction='none')
    loss=er[:,:,:6].mean()+.38*er[:,:,6:18].mean()+1.24*er[:,:,18:].mean()
    loss+=.20*F.binary_cross_entropy_with_logits(pred[:,:,21:],d['flags'][b])
    loss+=.25*(F.smooth_l1_loss(route[:,:9],d['aim'][b,:9],reduction='none')*d['valid'][b,None]).mean()
    loss+=.15*F.binary_cross_entropy_with_logits(route[:,9],d['aim'][b,9])
    for l,r in [(0,5),(6,9),(10,13)]:
        err=F.smooth_l1_loss(marks[:,l:r],d['p'][b,l:r],reduction='none').mean(1)
        mask=d['vis'][b,r]
        loss+=.09*(err*mask).sum()/(mask.sum()+1)+.035*F.binary_cross_entropy_with_logits(marks[:,r],mask)
    return loss

def paired(m,u,b):
    m.eval()
    a,h,_=m(u['im'][:,b].flatten(0,1).float()/127.5-1,u['x'][:,b].flatten(0,1),u['p'][:,b].flatten(0,1))
    q,r=a.chunk(2)
    z,w=h.chunk(2)
    delta=F.smooth_l1_loss(q[:,:,:21],r[:,:,:21],reduction='none')
    loss=delta[:,:,:6].mean()+.38*delta[:,:,6:18].mean()+1.24*delta[:,:,18:].mean()
    loss+=.20*F.mse_loss(q[:,:,21:].sigmoid(),r[:,:,21:].sigmoid())
    loss+=.18*F.smooth_l1_loss(z[:,:9],w[:,:9])+.15*F.mse_loss(z[:,9].sigmoid(),w[:,9].sigmoid())
    return loss

def train(k,kind,d,u,dev,epochs=4):
    net,z=network(k,dev)
    torch.manual_seed(51007+k)
    opt=torch.optim.AdamW(net.parameters(),lr=7.e-5,weight_decay=.008,fused=(dev=='cuda'))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1.5e-5)
    for t in range(epochs):
        tr=d['tr']
        stats=[]
        for b in tr[torch.randperm(len(tr),device=dev)].split(256):
            opt.zero_grad(set_to_none=True)
            base=supervise(net,d,b)
            ids=u['tr'][torch.multinomial(u['weight'],64,replacement=True)]
            reg=paired(net,u,ids)
            loss=base+(.7 if kind=='paired' else 0.)*reg
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([base.detach(),reg.detach()]))
        sched.step()
        print(kind,k,'epoch',t+1,'expert & consistency losses',torch.stack(stats).mean(0).tolist(),flush=True)
    z['net']=net.cpu().state_dict()
    z['info']=dict(config=cfg(k),source='land-fusion-'+str(k),variant=kind,epochs=epochs,weights='GR00T N1.7 frozen + local spatial head')
    return net.to(dev).eval(),z

@torch.no_grad()
def assess(models,d,u):
    def forecast(im,x,p):
        out=[]
        for m in models:
            m.eval()
            a,h,_=zip(*(m(im[b].float()/127.5-1,x[b],p[b]) for b in torch.arange(len(x),device=x.device).split(256)))
            a=torch.cat(a)[:,0]
            out.append((a[:,:21]*d['sy']+d['my'],a[:,21:],torch.cat(h)[:,9].sigmoid()))
        y,flag,phase=[torch.stack(v).mean(0) for v in zip(*out)]
        wheel=wheels(torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2,2))
        return y,flag>0,phase,wheel
    va=d['va']
    y,flag,phase,w=forecast(d['im'][va],d['x'][va],d['p'][va])
    target=d['target'][va,0]*d['sy']+d['my']
    diff=(y-target)
    contact=d['ix'][va]>=132
    speed=d['ix'][va]<=156
    mm=diff[contact,:6].reshape(-1,2,3).norm(dim=2).mean(0)*1.e3
    velo=float(diff[speed,18:20].norm(dim=1).mean())
    gt=d['flags'][va,0].bool()
    base=wheels(torch.where(gt[:,2:],0.,target[:,18:21]).clamp(-2,2))
    clean=dict(left_mm=float(mm[0]),right_mm=float(mm[1]),speed=velo,
               wheel_max_mean=float((w-base).abs().amax(1)[speed].mean()),grip_error=float((flag[:,0]!=gt[:,0]).float().mean()),
               brake_error=float((flag[:,2]!=gt[:,2]).float().mean()),phase_error=float(((phase>.5)!=d['aim'][va,9].bool()).float().mean()))
    ii=u['va']
    out=forecast(*(u[k][:,ii].flatten(0,1) for k in ['im','x','p']))
    (a,b),(g,h),(t,v),(r,s)=[z.chunk(2) for z in out]
    def disagreement(ix):
        err=(a-b)[ix,:6].reshape(-1,2,3).norm(dim=2)*1.e3
        wheel=(r-s)[ix].abs().amax(1)
        return dict(n=len(err),wheel=float(wheel.mean()),p90=float(wheel.quantile(.90)),wrist_mm=float(err.mean()),
                    left_mm=float(err[:,0].mean()),right_mm=float(err[:,1].mean()),brake=float((g[ix,2]!=h[ix,2]).float().mean()),
                    grip=float((g[ix,0]!=h[ix,0]).float().mean()),phase=float((t[ix]-v[ix]).abs().mean()))
    by_scene={str(int(j)):disagreement(u['scene'][ii]==j) for j in u['scene'][ii].unique()}
    balanced={k:sum(r[k] for r in by_scene.values())/len(by_scene) for k in next(iter(by_scene.values())) if k!='n'}
    return dict(expert=clean,held=balanced,by_scene=by_scene)

def main():
    assert os.environ['ECM_EXPERIMENT']==D.name
    assert int(os.environ['SLURM_ARRAY_TASK_ID'])==0
    dest=D/os.environ['SLURM_ARRAY_JOB_ID']/'0'
    dest.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.is_available()
    print('GPU',torch.cuda.get_device_name(),flush=True)
    encode()
    gc.collect()
    torch.cuda.empty_cache()
    dev='cuda'
    models,z=zip(*(network(k,dev) for k in [4,5]))
    assert all(torch.equal(z[0][k],z[1][k]) for k in ['mx','sx','my','sy'])
    d=demo_data(z[0],dev)
    u=pair_data(z[0],dev)
    out=dict(study='fit',source='land-fusion-4+5',n_train=802,n_dev=49,
             pair_train=u['scene'][u['tr']].unique().tolist(),pair_held=u['scene'][u['va']].unique().tolist(),
             epochs=4,variants={})
    for kind in ['frozen','demo','paired']:
        if kind!='frozen':
            models=[]
            for k in [4,5]:
                m,state=train(k,kind,d,u,dev)
                models.append(m)
                path=dest/f'{kind}-{k}.pt'
                torch.save(state,path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
                check=Landing(True)
                check.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['net'])
        metrics=assess(models,d,u)
        print(kind,metrics['expert'],metrics['held'],flush=True)
        out['variants'][kind]=metrics
        (dest/'partial.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    (dest/'partial.json').replace(dest/'summary.json')

def check():
    dev='cpu'
    torch.set_num_threads(3)
    net,z=network(4,dev)
    other,z2=network(5,dev)
    assert all(torch.equal(z[k],z2[k]) for k in ['mx','sx','my','sy'])
    d=demo_data(z,dev)
    idx=d['tr'][:40]
    u={k:torch.stack([d[k][idx]]*2) for k in ['x','im','p']}
    u.update(tr=torch.arange(30),va=torch.arange(30,40),weight=torch.ones(30),scene=torch.arange(40)//10)
    assert float(paired(net,u,u['tr']).detach())==0.
    a=assess([net,other],d,u)
    assert a['held']['wheel']==0. and a['held']['wrist_mm']==0.
    print('clean',a['expert'])
    d['tr']=d['tr'][:500]
    u['im'][1,:30]=u['im'][1,:30].flip(-1)
    m,_=train(4,'demo',d,u,dev,1)
    m2,_=train(4,'paired',d,u,dev,1)
    assert any(not torch.equal(a,b) for a,b in zip(m.parameters(),m2.parameters()))
    assert torch.equal(u['im'][0,u['va']],u['im'][1,u['va']])
    print('CPU self-tests passed')
if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    else:main()

"""Demonstration-only, whole-task training labels and causal input histories.
The only policy inputs here are measurements and previous accepted base controls.
The future-state tensors are never part of a serving input.
"""
from pathlib import Path
import numpy as np,torch,os,sys,json,csv,hashlib
from ground_data import load
from generalist_codec import encode,fk,previous
from night_start import allowed
from concurrent.futures import ProcessPoolExecutor
ROOT=Path('out/recheck/generalist')
D=ROOT/'aligned-v1'
J=Path('out/joint-pilot/features')
LAGS=(4,12,32,64)
FUTURE=(16,36,72)
WIDTH=98
F_WIDTH=11
def manifest():
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split'] in ('train','dev')]
    assert len(rows)==851 and len({r['episode'] for r in rows})==851 and len({r['action_hash'] for r in rows})==851
    assert sum(r['split']=='train' for r in rows)==802
    return rows
def measure(q,v):
    o=fk(q)[:,0]
    p=o[:,:,:3,3].flatten(1)
    r=o[:,:,:2,:3].flatten(1)
    return torch.cat([p,r,q,v],1)
def context(sig):
    return torch.cat([sig[:,0],(sig[:,:1]-sig[:,1:]).flatten(1)],1)
def history(q,a,t):
    idx=(t[:,None]-torch.tensor((0,)+LAGS)[None]).clamp_min(0)
    x,j=idx.unique(return_inverse=True)
    z=measure(q[x],previous(a,x)[:,16:])
    return context(z[j])
def forecast(q,a,t):
    idx=t[:,None]+torch.tensor(FUTURE)[None]
    valid=idx<len(q)
    idx=idx.clamp_max(len(q)-1)
    u,j=idx.unique(return_inverse=True)
    future=fk(q[u])[:,0,:,:3,3].flatten(1)[j]
    now=fk(q[t])[:,0,:,:3,3].flatten(1)
    vel=previous(a,torch.arange(len(a)+1))[:,16:]
    travel=vel.cumsum(0)/50.
    return torch.cat([future-now[:,None],travel[idx]-travel[t,None],-a[idx,14:16]],2),valid
def data(row):
    assert allowed(ROOT)
    i=int(row['episode'])
    target=D/f'{i:03d}.pt'
    if target.is_file():return i,int(torch.load(target,mmap=True,weights_only=True)['ix'].numel())
    f=J/f'{i:03d}.pt'
    inp=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    _,cmd,raw=load(i)
    assert row['action_hash']==hashlib.sha256(cmd.tobytes()).hexdigest()
    a,q=torch.from_numpy(cmd),torch.from_numpy(raw)
    ix=inp['ix'].clone()
    assert ix[0]==0 and (ix[1:]>ix[:-1]).all() and torch.equal(q[ix],inp['raw'])
    y=a[ix[:,None]+torch.arange(16)]
    assert torch.equal(y,inp['y']) and (inp['episode']==i).all()
    h=history(q,a,ix)
    assert h.shape==(len(ix),WIDTH*(1+len(LAGS))) and not h[0,WIDTH:].any() and (h[0,95:98]==0).all()
    assert torch.isfinite(h).all()
    future,valid=forecast(q,a,ix)
    switches=torch.where((a[1:,14:16].sign()!=a[:-1,14:16].sign()).any(1))[0]+1
    dist=(ix[:,None]-switches[None]).abs().min(1).values if len(switches) else ix.new_full(ix.shape,99999)
    y=encode(y)
    assert torch.isfinite(y).all() and torch.isfinite(future).all()
    d=dict(ix=ix,context=h,target=y,future=future,valid=valid,edge=dist<=16,
           episode=torch.full_like(ix,i),dev=torch.full_like(ix,row['split']=='dev',dtype=torch.bool))
    torch.save(d,target.with_suffix('.tmp'))
    target.with_suffix('.tmp').replace(target)
    return i,len(ix)
def stats(rows):
    allsets=[]
    for r in rows:
        if r['split']=='dev':continue
        p=D/f"{int(r['episode']):03d}.pt"
        e=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
        assert not e['dev'].any()
        allsets.append(e)
    assert len(allsets)==802
    h,y,f,w=[torch.cat([e[k] for e in allsets]) for k in ['context','target','future','valid']]
    y=y.reshape(-1,24)
    f=f[w]
    hm,hs=h.mean(0),h.std(0).clamp_min(.02)
    mu=y.mean(0);sd=y.std(0).clamp_min(.012)
    mu[21:]=0.;sd[21:]=1.
    fm,fs=f.mean(0),f.std(0).clamp_min(.025)
    x=dict(hm=hm,hs=hs,mu=mu,sd=sd,fm=fm,fs=fs,training=len(h),episodes=len(allsets))
    dest=D/'stats.pt'
    assert not dest.exists()
    torch.save(x,dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    print('STATS',len(h),mu.tolist(),sd.tolist(),flush=True)
def main():
    torch.set_num_threads(1)
    rows=manifest()
    D.mkdir(exist_ok=True)
    if sys.argv[1:]==['--check']:
        for r in (rows[0],rows[349],rows[-1]):print(data(r))
        return
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=6
    with ProcessPoolExecutor(max_workers=6) as pool:
        for j,v in enumerate(pool.map(data,rows)):
            if j%40==0:print('cached',j+1,v,flush=True)
    stats(rows)
    (D/'manifest.json').write_text(json.dumps([{k:r[k] for k in ['episode','split','batch','action_hash']} for r in rows],indent=2))
    print('PASS',len(rows))
if __name__=='__main__':main()


"""Offline causal errors vs exact zero-start training episodes and verified rollouts.
Reports only, no learned weights, inference modifications or hardware access."""
import numpy as np,torch
from scipy.spatial.transform import Rotation
from generalist_audit import BASE,D,read,write,digest
from generalist_audit_v4 import bases
from generalist_audit_v2 import npz
from generalist_audit_camera import model_rows
from generalist_audit_signed import onset
from generalist_codec import accepted
from ground_data import load
from pathlib import Path
T=np.arange(0,1200,4)
def values(q,prior,cmd):
    assert len(q)==len(prior)==300
    xyz=cmd[:1200,:14].reshape(300,4,2,7)[..., :3].astype(float)
    p,r,u,v=bases(q,prior,T==0)
    p=p.reshape(-1,2,3);u=u.reshape(-1,2,3)
    assert abs(xyz[:-1,-1]-u[1:]).max()<1.e-6
    current=u-p
    update=xyz[:,-1]-u
    e=np.linalg.norm(current,axis=2)
    next_e=np.linalg.norm(current+update,axis=2)
    angle=Rotation.from_matrix((r.swapaxes(-2,-1)@v).reshape(-1,3,3)).magnitude().reshape(-1,2)
    projection=np.sum(update*current,axis=2)/np.maximum(e,.001)
    return dict(pos=e*1000,z=current[...,2]*1000,angle=np.rad2deg(angle),delta=np.linalg.norm(update,axis=2)*1000,
        projection=projection*1000,delta_z=update[...,2]*1000,next_error=next_e*1000)
def reference():
    cache=D/'tracking-131.npz'
    if not cache.exists():
        rows=[]
        for r in read(BASE/'night-generalist-approach/train/index.json')['episodes']:
            i=int(r['episode']);assert r['split']=='train'
            _,a,q=load(i)
            assert not q[0].any()and digest(a)==r['action_hash']
            prev=accepted(torch.from_numpy(a[T-1])).numpy()
            prev[0]=0
            rows.append(values(q[T],prev,a))
        assert len(rows)==131
        np.savez(cache,**{k:np.stack([s[k]for s in rows])for k in rows[0]})
    with np.load(cache)as f:return dict(f)
def sustained(t,x):
    hit=onset(t,x,.5,n=4)
    return hit
def runs(x):return np.flatnonzero(np.diff(np.r_[False,x,False])).reshape(-1,2)
def sustained_mm(d,t):
    lv=d>t
    seq=runs(lv)
    if not len(seq):return dict(n=0,longest=0,first=None)
    return dict(n=int(lv.sum()),longest=int(np.diff(seq,axis=1).max()),first=sustained(T,lv.astype(float)))
def pctl(x):return np.percentile(x,[50,90,95,99,99.9,100]).round(2).tolist()
def fingerprint(summary):
    out={}
    for name,mask in [('early',(T>=4)&(T<350)),('late',(T>=350)&(T<1200))]:
        out[name]={k:pctl(v[:,mask])for k,v in summary.items()}
    return out
def main():
    torch.set_num_threads(1)
    ref=reference()
    p99=np.quantile(ref['pos'][:,1:].max(2),.99)
    prototype=np.array([sustained_mm(v.max(1),p99)['longest'] for v in ref['pos']])
    cut=max(4,int(np.quantile(prototype,.95,method='higher'))+1)
    base=np.array([int(onset(T,v.max(1),p99,cut)is not None) for v in ref['pos']])
    print('P99 and required repeats',p99,cut,'training excursions',base.sum())
    print('Training tracking',fingerprint(ref))
    rows=[]
    cases={row['folder']:row for row in model_rows()if 'prior_pos'in row['ledger'].get('checkpoint',{}) and row['steps']>=1200}
    extra=read(D/'continuation-inventory.json')['rows']
    for r in extra:
        if r['status']!='Verified':continue
        f=r['approach']['path']
        if f not in cases:cases[f]=dict(folder=f,scene=r['scene'],variant=r['variant'],ledger=r['ledger'],steps=r['accepted'])
    for f,row in cases.items():
        folder=Path(f)
        z=npz(folder,'robot');a=npz(folder,'trace')['cmd']
        if not np.array_equal(z['tick'][:300],T):continue
        val=values(z['q'][:300],z['prev'][:300],a)
        e=val['pos'];maxerr=e.max(1)
        h=e.argmax(1)
        forward=(val['projection'][np.arange(len(h)),h])
        fit=row['ledger']['checkpoint']
        onset_t=onset(T,maxerr,p99,cut)
        exceed=maxerr>p99;over=maxerr>.25*1.e3
        def report(idx):
            if not idx.any():return None
            return dict(n=int(idx.sum()),continued_fraction=round(float(np.mean(forward[idx]>0)),3),
              mean_outward_step_mm=round(float(forward[idx].mean()),2),signed_right_z_step_mm=round(float(val['delta_z'][idx,1].mean()),2))
        j=np.where(over)[0]
        summary=dict(job=folder.parts[-3],folder=f,scene=row['scene'],model=row['variant'],anchor=fit['prior_pos'],
          onset=onset_t,peak_mm=round(float(maxerr.max()),2),outside=report(exceed),over_250=report(over),
          onset_250=int(T[j[0]])if len(j)else None,longest=sustained_mm(maxerr,p99)['longest'])
        rows.append(summary)
        print(summary['model'],summary['scene'],summary['onset'],summary['longest'],summary['peak_mm'],summary['over_250'])
    write('tracking-support.json',dict(n=131,trajectory_reference=fingerprint(ref),threshold_mm=float(p99),duration_ticks=4*cut,
        train_excursions=int(base.sum()),rows=rows,method='Maximum Euclidean residual across hands at query, previous accepted minus measured. Pooled training p99 is over exact zero-start 131 train demonstrations, ticks 4–1196. Duration is one query longer than training p95 longest excursion, minimum four queries. Calibration set itself, no guarantee. At each query, prospective outward motion is the scalar projection of the following issued four-command target change onto the current direction of error for the worse-tracked wrist. Positive means command movement away from current measurement, not proof of future drift. Percentiles 50 90 95 99 99.9 max.'))
if __name__=='__main__':main()

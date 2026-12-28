"""Before-contact state support in measured training and model trajectories.

The pose alignment operations here are descriptive lower bounds only. This
standalone diagnostic has no actor input, simulator, motor or training path.
"""
from pathlib import Path
import sys,torch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
from generalist_audit import BASE,D,digest,read,write
from generalist_audit_v2 import digest_file,npz
from generalist_audit_camera import model_rows
from generalist_codec_intent import index,raw
from generalist_codec_open import fingers,HINGE,OUT
from geometry import fk
CACHE=D/'approach-ext-v2.npz'
TL=np.arange(0,801,4)
START=np.array([.4,-.85,np.pi/2])
def points(q,w,R):
    c,u,_=fingers(q,w,R*np.array([1.,-1.,-1.]))
    return np.concatenate([w,c.reshape(len(q),4,3)],1)
def build():
    if CACHE.is_file():return
    rows=index()
    styles={int(r['episode']):int(r['style'])for r in read(OUT/'styles.json')['cases']}
    assert len(rows)==len(styles)==216
    samples=[]
    for row in rows:
        i=int(row['episode'])
        assert row['split']=='train'
        a,q,w,r,body,obj,lid=raw(row)
        z=np.load(OUT/'raw'/f'{i:03}.npz',allow_pickle=False)
        onset=int(z['onset'])
        assert 135<=onset<=365 and np.array_equal(z['q0'],q[0])
        T=np.minimum(np.arange(0,373,4),onset)
        parts=points(q[T],w[T],r[T])
        origin=body[T,:2].astype(float)
        yaw=Rotation.from_quat(body[T,3:]).as_euler('xyz')[:,2]
        overlap,ka,kb=np.intersect1d(T,z['t'],return_indices=True)
        if len(overlap):assert abs(parts[ka,:2]-HINGE-z['world_w'][kb]).max()<1.e-6
        samples.append(dict(episode=i,zero=not q[0].any(),style=styles[i],onset=onset,points=parts,tick=T,
                            rot=r[T],body=np.c_[origin,yaw],first_lift=float(np.max(lid[T]))))
        if len(samples)%65==0:print('Training trajectory',len(samples),flush=True)
    np.savez(CACHE,**{k:np.stack([s[k]for s in samples])for k in samples[0]},style_sha=digest_file(OUT/'styles.json'))
def live(folder):
    z=npz(Path(folder),'robot')
    T=TL
    j=np.searchsorted(z['tick'],T)
    assert np.array_equal(z['tick'][j],T)
    q=z['q'][j];w=z['p'][j].astype(float)
    r=Rotation.from_quat(z['r'][j].reshape(-1,4)).as_matrix().reshape(len(T),2,3,3)
    u=fk(torch.from_numpy(q))[:,0].numpy().astype(float)
    R=(r*np.array([1.,-1.,-1.]))@u[...,:3,:3].swapaxes(-1,-2)
    b=w-(R@u[...,:3,3:])[...,0]
    yaw=np.arctan2(R[...,1,0],R[...,0,0])
    assert np.max(abs(b[:,0]-b[:,1]))<5.e-5 and np.max(abs(yaw[:,0]-yaw[:,1]))<5.e-5
    return dict(tick=TL,points=points(q,w,r),rot=r,body=np.c_[b.mean(1)[:,:2],yaw.mean(1)],jaw=z['g'][j])

from scipy.spatial import cKDTree
MODES=('world','recenter','body','optimal')
def landmarks(p,b):
    # p is six xyz landmarks. Normalize at the observed reset, then separately
    # compare intrinsic arm shape in the moving body basis. Leave all heights intact.
    def fixed(c,yaw):
        R=Rotation.from_euler('z',np.atleast_1d(START[2]-yaw).reshape(-1,1)).as_matrix()
        placed=(p-np.concatenate((c,np.zeros_like(c[...,:1])),axis=-1)[...,None,:])@R.swapaxes(-2,-1)
        return placed+np.array([*START[:2],0.])
    return dict(world=p,recenter=fixed(b[0,:2],b[0,2]),body=fixed(b[:,:2],b[:,2]),optimal=p)
def canon(p):
    a=p.copy()
    a[:,:,:2]-=a[:,:,:2].mean(1,keepdims=True)
    return a
def prepare(points):
    # Closed-form least squares best planar rigid transform. XY translation and
    # rotation can change arbitrarily for every sample independently. This is
    # more permissive than any single physical correction.
    x=canon(points)
    xy=x[:,:,:2]
    return ((x*x).sum((1,2)),x[:,:,2],xy.reshape(len(x),12),
            (xy[:,:,[1,0]]*np.array([-1,1])).reshape(len(x),12))
def optimal(X,Y,ref,exclude=None):
    r,u,a,b=prepare(X)
    s,v,c,_=prepare(Y)
    out=[];arg=[]
    for j in range(0,len(X),96):
        z=slice(j,j+96)
        w=np.hypot(a[z]@c.T,b[z]@c.T)
        d=r[z,None]+s[None]-2*(u[z]@v.T+w)
        if exclude is not None:d[exclude[z,None]==ref[None]]=np.inf
        i=d.argmin(1)
        out.extend(d[np.arange(len(i)),i])
        arg.extend(i)
    return np.sqrt(np.maximum(out,0)),np.asarray(arg)
def errors(X,Y,ref,exclude=None):
    out={}
    for mode in MODES:
        x,y=X[mode],Y[mode]
        if mode=='optimal':
            d,index=optimal(x,y,ref,exclude)
        else:
            tree=cKDTree(y.reshape(len(y),-1))
            k=1 if exclude is None else np.bincount(ref).max()+1
            d,index=tree.query(x.reshape(len(x),-1),k=k)
            if exclude is not None:
                ok=ref[index]!=exclude[:,None]
                assert ok.any(1).all()
                j=np.arange(len(index)),ok.argmax(1)
                d,index=d[j],index[j]
        out[mode]=np.stack([d*1000/np.sqrt(6),index],1)
    assert np.all(out['optimal'][:,0]<=out['body'][:,0]+.015)
    return out
def train_set(only_zero):
    with np.load(CACHE)as f:z=dict(f)
    current={int(r['episode']):int(r['style'])for r in read(OUT/'styles.json')['cases']}
    assert all(current[int(e)]==int(s)for e,s in zip(z['episode'],z['style']))
    take=np.flatnonzero(z['zero']if only_zero else np.ones_like(z['zero'],bool))
    pool=[];ep=[];ids=[];style=[];tip=[]
    for j in take:
        t=z['tick'][j]
        choose=np.r_[True,np.diff(t)>0]
        p=z['points'][j,choose]
        b=z['body'][j,choose]
        pool.append(landmarks(p,b))
        ids.extend(t[choose]);ep.extend([j]*len(p));style.extend([z['style'][j]]*len(p))
        tip.extend([False]*(len(p)-1)+[True])
    Y={mode:np.vstack([v[mode]for v in pool])for mode in MODES}
    ep=np.array(ep);ids=np.array(ids);style=np.array(style);tip=np.array(tip)
    # Sample every 12 ticks for the independent calibration, plus onset.
    im=((ids>=24)&(ids%12==0))|tip
    hold={k:v[im]for k,v in Y.items()}
    ck=errors(hold,Y,ep,ep[im])
    crit={k:float(np.percentile(v[:,0],95))for k,v in ck.items()}
    # Endpoints for style assessment. Distances are between observed successful
    # onset poses and do not use a post-lift or future wrist target.
    view={k:v[tip]for k,v in Y.items()}
    cl=errors(view,view,ep[tip],ep[tip])
    threshold={k:float(np.percentile(v[:,0],95))for k,v in cl.items()}
    return dict(n=len(take),starts=ep,ids=ids,style=style,tip=tip,calibration=len(hold['body']),
                   Y=Y,crit=crit,threshold=threshold,endpoint=view,endpoint_styles=style[tip])
def panel():
    cases=[]
    for row in model_rows():
        if row['steps']<800:continue
        f=Path(row['folder'])
        z=live(f)
        hit=row['events'].get('1a_lid_lifted_1cm')
        stop=min(800, int(np.floor(hit*50)) if hit is not None else 500)
        j=np.flatnonzero(TL<=stop)
        tags=dict(path=str(f),variant=row['variant'],scene=row['scene'],stop=stop,
                  first_lift_s=hit,start_xy_yaw=z['body'][0].tolist(),id=f.parts[-3:],
                  jaw=z['jaw'][j].max(0).tolist())
        cases.append((tags,j,landmarks(z['points'][j],z['body'][j])))
    return cases
def sustained(value,threshold,t):
    m=value>threshold
    if len(m)<4:return None
    hit=np.flatnonzero(np.convolve(m.astype(int),np.ones(4,dtype=int),'valid')==4)
    return int(t[hit[0]])if len(hit) else None

def analyze(ref,cases):
    p={k:np.vstack([x[k]for _,_,x in cases])for k in MODES}
    val=errors(p,ref['Y'],ref['starts'])
    end=errors(p,ref['endpoint'],ref['starts'][ref['tip']])
    out=[]
    i=0
    for tags,j,x in cases:
        rec=dict(tags)
        t=TL[j]
        take=slice(i,i+len(t));i+=len(t)
        rec['modes']={}
        for k in MODES:
            d=val[k][take,0]
            e=end[k][take,0]
            g=e.argmin();which=int(end[k][take,1][g])
            cut=ref['crit'][k]
            match=ref['threshold'][k]
            rec['modes'][k]=dict(first=sustained(d,cut,t),first2=sustained(d,cut*2,t),
                 at={int(h):float(round(err,1))for h,err in zip(t,d)if h%20==0},
                 above=int((d>cut).sum()),n=len(t),
                 contact_mm=round(float(e[g]),1),contact_tick=int(t[g]),
                 within=bool(e[g]<=match),style=int(ref['endpoint_styles'][which]))
        out.append(rec)
    print('Training',ref['n'],'nearest p95 mm',np.round(list(ref['crit'].values()),2),
          'end p95 mm',np.round(list(ref['threshold'].values()),2),flush=True)
    for r in out:
        if not (r['variant'].startswith('forecast')or r['variant'].startswith('overlap')or r['variant'].startswith('balanced')or r['scene'] in (7458,5213)): continue
        print(r['variant'],r['scene'],[v['first']for v in r['modes'].values()],
            [v['at'].get(120)for v in r['modes'].values()],
            [v['contact_mm']for v in r['modes'].values()],flush=True)
    return dict(**{k:ref[k]for k in ('n','calibration','crit','threshold')},rows=out)
def main():
    torch.set_num_threads(1);build()
    cases=panel()
    values={name:analyze(train_set(zero),cases)for name,zero in [('zero',True),('all',False)]}
    write('approach-geometry.json',dict(**values,method='Nearest distance to any pre-opening successful demonstration posture. Six landmarks are two wrist and four distal-finger centers. Distances are RMS mm. Time is free to vary. Each reference frame is compared only to other episodes to estimate the upper 95th percentile of nearest distances. First deviation is the first of four consecutive measurements exceeding that level, sampled every four ticks. A second criterion doubles the threshold. Preview includes up to the 1cm event or tick 500 on misses, truncated at 800 ticks. World is measured, recenter removes only the starting planar base offset, body ignores all achieved base displacement and yaw, and optimal allows arbitrary independent planar rigid alignment per frame, an idealized shape-only lower bound. Endpoint compares with poses at 1cm onset, including the corresponding empirical threshold. No counterfactual contact/resimulation is inferred.'))
if __name__=='__main__':main()

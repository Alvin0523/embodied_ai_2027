"""Find and characterize common whole-body approach patterns using TRAIN trajectories.
Class centres are never returned to a live model. At most a label and prior are used.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from generalist_trajectory_data import load
from generalist_data import manifest
from night_start import allowed
from generalist_codec_sync_data import emit
import torch
R=Path('out/recheck/generalist-render')
INPUT=R/'public-v18'
SRC=R/'bar-v18'
OUT=R/'plans-v19'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def distances(x,c):return np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None]-2*(x@c.T))
def kmeans(x,k,seed):
    rng=np.random.default_rng(seed)
    centers=[x[rng.integers(len(x))]]
    for i in range(1,k):
        d=distances(x,np.stack(centers)).min(1)
        centers.append(x[rng.choice(len(d),p=d/d.sum())])
    c=np.stack(centers)
    ids=np.full(len(x),-1)
    for _ in range(100):
        nextid=distances(x,c).argmin(1)
        if np.array_equal(nextid,ids):break
        ids=nextid
        for i in range(k):
            if (ids==i).any():c[i]=x[ids==i].mean(0)
    perm=np.argsort(-np.bincount(ids,minlength=k),kind='stable')
    return float(((x-c[ids])**2).sum()),np.argsort(perm)[ids]
def group(x,st,opening,k):
    runs=sorted((kmeans(x,k,3316+i) for i in range(20)),key=lambda v:v[0])
    cost,id=runs[0]
    bins=np.bincount(id,minlength=k)
    assert bins.min()>0
    groups=[]
    for j in range(k):
        cohort=id==j
        sub=st[cohort]
        tab=np.bincount(sub+1,minlength=4)
        onset=opening[cohort]
        groups.append(dict(n=int(cohort.sum()),style_histogram=tab.tolist(),
                       lift_time_quantiles=np.percentile(onset,[10,50,90]).round(1).tolist(),
                       rms=float(np.sqrt(x[cohort].var(0).mean()))))
    overlap=[]
    for _,other in runs[1:]:
        tab=np.bincount(other[id==0],minlength=k)
        overlap.append(float(np.max(tab/(bins[0]+np.bincount(other,minlength=k)-tab))))
    return id,dict(k=k,sizes=bins.tolist(),explained=round(1-cost/((x-x.mean(0))**2).sum(),4),
        dominant_overlap_q=np.round(np.percentile(overlap,[10,50,90]),3).tolist(),groups=groups)
def main():
    torch.set_num_threads(1)
    assert allowed(Path('out/recheck/generalist')) and not (OUT/'summary.json').exists()
    OUT.mkdir(exist_ok=True)
    assert sha(INPUT/'index.json')=='52ea0152e4eb39013ea6fb4684d3cd0559c571b525e26ca1df60db71dfcb3d62' and sha(SRC/'index.json')=='0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611'
    bars={r['episode']:r for r in read(SRC/'index.json')['records']}
    records={r['episode']:r for r in read(INPUT/'index.json')['records']}
    examples={int(r['episode']):r for r in manifest() if r['split']=='train'}
    assert set(examples)==set(records)==set(bars) and len(examples)==802
    ids=[];style=[];starts=[];features=[]
    for i,r in sorted(records.items()):
        f=INPUT/'train'/f'{i:03}.pt'
        assert sha(f)==r['sha256']
        z=load(f)
        b=bars[i]
        assert z['episode']==i and z['split']==r['split']==b['split']=='train'
        assert z['action_hash']==r['action_hash']==b['action_hash']==examples[i]['action_hash']
        t=z['ix'].numpy()
        assert (np.diff(t)>0).all()
        x=z['features'][:,:10].double().numpy()
        onset=b['onset']
        assert 0<onset<b['stable_tick']<t[-1]
        # Uniform control time captures different initiation speeds. Relative
        # progress represents the spatial shape independent of speed.
        qs=np.r_[np.linspace(0,160,21),np.linspace(0,onset,18),
                 np.linspace(onset,b['stable_tick'],7),np.linspace(0,b['stable_tick'],7)]
        a=np.column_stack([np.interp(qs,t,h) for h in x.T])
        # Local coordinates factor base translation out of the hand channels.
        p=a[:,4:].reshape(-1,2,3).copy()
        p[:,:,:2]-=a[:,None,:2]
        c,s=a[:,2:4].T
        p[:,:,:2]=np.stack([p[:,:,0]*c[:,None]+p[:,:,1]*s[:,None],
                               p[:,:,1]*c[:,None]-p[:,:,0]*s[:,None]],axis=-1)
        features.append(np.column_stack((a[:,:4],p.reshape(len(qs),6))))
        starts.append(onset);ids.append(i);style.append(b['style'] if b['style_valid'] else -1)
    v=np.stack(features)
    # One scale per channel across the whole population, cap very weak axes.
    x=((v-v.mean(0))/np.maximum(.09,v.std((0,1)))).reshape(len(v),-1)
    st=np.array(style);starts=np.array(starts)
    result={};labels={}
    for k in (2,3,4,6,8,12,16):
        y,out=group(x,st,starts,k)
        labels['k'+str(k)]=y
        result[str(k)]=out
        print(k,out['sizes'],out['explained'],out['dominant_overlap_q'],out['groups'][0]['style_histogram'],flush=True)
    p=OUT/'labels.npz'
    np.savez(p,episode=ids,**labels)
    emit(OUT/'summary.json',dict(split='train',count=len(ids),clusters=result,
         source=sha(INPUT/'index.json'),events=sha(SRC/'index.json'),sha256=sha(p),script=sha(Path(__file__))))
if __name__=='__main__':main()

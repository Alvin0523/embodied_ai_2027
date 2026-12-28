"""CPU-only cross-appearance check using train perturbations with separate synthetic holdouts."""
import json
from pathlib import Path
import numpy as np
import torch
from generalist_render_verify import location,load,read,digest
from generalist_render_features import spatial
from night_generalist_render import emit,PROJECT
def get(d,part,split):
    p=d/str(part)/split
    return spatial(load(p/'features.pt')),load(p/'labels.pt')['se2'].double()
def real_queries():
    p=PROJECT/'out/recheck/generalist-render/targets-v1'
    validated=read(p/'index.json')['records']
    xs=[];ys=[]
    for r in validated:
        i=r['episode']
        assert r['split']=='train'
        if r['offset']!=0:continue
        key=f'{i:03}.pt'
        x=load(PROJECT/'out/joint-pilot/features'/key)
        if x['raw'][0].any():continue
        assert not x['ix'][0] and x['episode'][0]==i
        old=load(p/'train'/key)
        assert r['action_hash']==old['action_hash']
        ys.append(old['se2'][0].clone())
        xs.append(spatial({k:x[k][:1]for k in ('vl','image')}))
    assert len(xs)==131
    return torch.cat(xs,0),torch.stack(ys).double()
def run(real):
    torch.set_num_threads(1)
    d=location();ready=read(d/'verified.json')
    for i in ('0','1'):assert ready['shards'][i]['summary_sha256']==digest(d/i/'summary.json')
    groups={str(i)+'-'+k:get(d,i,k) for k in ('train','heldout','original') for i in range(2) if i==0 or k!='original'}
    if real:groups['real_train_zero']=real_queries()
    x,y=[torch.cat([r[j] for r in groups.values()],0) for j in range(2)]
    loc={};n=0
    for k,(rows,_) in groups.items():loc[k]=slice(n,n+len(rows));n+=len(rows)
    result={}
    for camera,z in [('head',x[:,0]),('wrists',x[:,1:]),('all',x)]:
        vec=z.flatten(1)
        gram=vec@vec.T
        for split,train in [('dark',loc['0-train']),('normal',loc['1-train']),('both',slice(0,2048))]:
            # Fit means and scale to training rows only.
            B=gram[:,train].double()
            C=B-B.mean(1,keepdims=True)
            C=C-C[train].mean(0)
            C/=C[train].diagonal().mean()
            t=y[train];mu=t.mean(0)
            coeff=torch.linalg.solve(C[train]+.1*torch.eye(len(t),dtype=torch.double),t-mu)
            pred=mu+C@coeff
            summary={}
            for key,ix in loc.items():
                if key.endswith('-train'):continue
                err=pred[ix]-y[ix]
                a=err[:,:2].norm(dim=1)*1000
                b=err[:,2].abs().rad2deg()
                summary[key]=[round(float(a.mean()),3),round(float(b.mean()),3),round(float(a.quantile(.95)),3)]
            result[camera+'_'+split]=summary
            print(camera,split,summary,flush=True)
    emit(d/('combined-real.json' if real else 'combined.json'),dict(results=result,
         metric='mean XY mm, mean absolute yaw degrees, p95 XY mm',
         note='Frozen image readout only, world translation in the reset basis. Tested on previously held-out synthetic perturbations and 11 original control rows from the same training demonstration. No behavioral success inference. If present, real_train_zero is an additional training-only transfer diagnostic.'))
if __name__=='__main__':
    import sys
    run('--real' in sys.argv)

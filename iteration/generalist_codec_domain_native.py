"""Extract native frozen image features on CPU at public recorded reset frames.

No policy action is obtained. Only the image backbone and its normalizer run.
Live videos are compressed diagnostic records, not raw policy payloads.
"""
from pathlib import Path
import time,os,resource
import json,numpy as np,av,torch
from types import SimpleNamespace
from generalist_codec_audit import ROOT,save
from generalist_codec_check import read_first
from generalist_approach import records
from generalist_data import J
from ground_data import CAMS
BASE=Path('out/recheck/night-generalist-trial-a/94740')

def raw(which):
    if isinstance(which,int):
        assert which in records('train') or which in records('dev')
        f=J.parent/'frames'/f'{which:03}.npz'
        return {k:read_first(f,k,1).copy() for k in CAMS}
    d=BASE/which
    assert not np.load(d/'robot.npz')['q'][0].any()
    data={}
    for k in CAMS:
        with av.open(str(next((d/'run'/'episodes').rglob(k+'.mp4')))) as source:
            source.streams.video[0].thread_count=1
            frame=next(source.decode(video=0))
            assert frame.pts==0
            data[k]=frame.to_ndarray(format='rgb24')[None]
    return data

def packet(item):
    x=item['vl'][0][item['image'][0].bool()].float()
    assert x.shape==(192,2048) and torch.isfinite(x).all()
    return x.reshape(3,64,2048)
def cached(i):
    d=torch.load(J/f'{i:03}.pt',mmap=True,weights_only=True,map_location='cpu')
    assert d['ix'][0]==0 and not d['raw'][0].any()
    return d
def norm(x):return torch.nn.functional.normalize(x,dim=-1)

@torch.inference_mode()
def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    start=time.monotonic()
    from eval_galbot import load
    from joint_features import Whole
    print('Imports',time.monotonic()-start,flush=True)
    p,pre,_=load('cpu')
    p.config.use_bf16=False
    n=p._groot_model
    n.requires_grad_(False).eval()
    m=SimpleNamespace(net=n,policy=p,pre=pre,h=n.action_head)
    print('CPU loaded',time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    data={};checks={}
    for key in [541,67,'1','2']:
        item=Whole.build(m,raw(key),torch.zeros((1,77)))
        data[str(key)]=packet(item)
        if isinstance(key,int):
            old=cached(key)
            for k in ['state','image','att']:assert torch.equal(item[k][0],old[k][0])
            sim=(norm(packet(old).flatten(1))*norm(data[str(key)].flatten(1))).sum(-1)
            checks[str(key)]=sim
            print('Witness',key,sim.tolist(),flush=True)
            assert sim.min()>.98
        print('Processed',key,round(time.monotonic()-start,1),flush=True)
    torch.save(data,ROOT/'domain-native.pt')
    ref_ids=list(records('train'))
    tr=torch.stack([packet(cached(i)) for i in ref_ids])
    z=torch.stack([data['1'],data['2']]+[packet(cached(i)) for i in records('dev')])
    metrics={}
    for label,ref,query in [('tokens',tr.flatten(2),z.flatten(2)),('mean',tr.mean(2),z.mean(2))]:
        ref=norm(ref);query=norm(query)
        def dot(a,b):return torch.einsum('iqd,jqd->ijq',a,b)
        sim=dot(query,ref)
        train=dot(ref,ref)
        train[torch.arange(len(train)),torch.arange(len(train))]=-1.
        metrics[label]=dict(train_nearest_p05_p50_p95=np.quantile(train.amax(1).numpy(),[.05,.5,.95],axis=0),
            nearest_cos=sim.amax(1),nearest_episode=np.asarray(ref_ids)[sim.argmax(1).numpy()],
            median_cos=sim.median(1).values)
        print(label,metrics[label],flush=True)
    save('domain-native.json',dict(checks=checks,query=['94740/1','94740/2']+list(records('dev')),
         cameras=list(CAMS),metrics=metrics,elapsed_s=time.monotonic()-start,
         caveat='Decoded reset frames from lossy video, native branch only. No action head or optimizer run.'))
if __name__=='__main__':run()

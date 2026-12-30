"""Evaluate the opening heads on the same scene panel as live, from-reset policies."""
from pathlib import Path
import os,json,sys,hashlib,random
import numpy as np
import torch
from night_start import allowed,checksum
from night_chain import First,read,save,seed_all,audit
from night_pose_trial import Fingerprint
from landing_model import L,Landing,cfg
DATA=Path('out/recheck/night-style')
ROOT=DATA.parent/os.environ.get('ECM_EXPERIMENT','night-style-live')
SRC=DATA/(DATA/'job.id').read_text().strip()/'0'
KINDS=('frozen','demo','paired')
def weights(kind,k,src=SRC):
    assert kind in KINDS and k in (4,5)
    return L/'models'/f'land-fusion-{k}.pt' if kind=='frozen' else src/f'{kind}-{k}.pt'
def members(kind):
    return [dict(path=str(p),sha256=checksum(p)) for p in (weights(kind,k) for k in [4,5])]

def load(kind,manifest,device):
    nets=[]
    assert len(manifest)==2
    for k,r in zip([4,5],manifest):
        path=weights(kind,k)
        assert r['path']==str(path) and checksum(path)==r['sha256']
        z=torch.load(path,weights_only=True,map_location='cpu')
        assert z['info']['config']==cfg(k) and z['info'].get('variant','frozen')==kind
        m=Landing(True)
        m.load_state_dict(z['net'])
        nets.append((m.eval().to(device),z))
    assert all(torch.equal(nets[0][1][key],nets[1][1][key]) for key in ['mx','sx','my','sy'])
    return nets

def attach(spatial,kind,manifest):
    old=spatial.variants
    new=load(kind,manifest,'cuda')
    for (_,a),(_,b) in zip(old,new):
        for key in ('mx','sx','my','sy'):assert torch.equal(a[key],b[key])
    spatial.variants=new
    spatial.info=[z['info'] for _,z in new]

def plan():
    r=read(SRC/'summary.json')
    first=read(DATA.parent/'evening/extended/plan.json')[0]
    assert first['reference']['approach']=='fusion2' and first['mode']=='reference'
    held=r['pair_held']
    assert len(held)==6
    known={e['scene'] for e in read(DATA.parent/'night-lid-data/panel.json')}|set(r['pair_train'])|set(held)
    rng=random.Random(219829)
    fresh=rng.sample(sorted(set(range(1000,10001))-known),2)
    scenes=[held[0],fresh[0],held[3],held[2],held[1],fresh[1],held[4],held[5]]
    hashes={kind:members(kind) for kind in KINDS}
    return [dict(reference=first['reference'],scene=scene,pair=i,variant=kind,weights=hashes[kind],
                 cohort='separate' if scene in fresh else 'camera-held',mode='reference',adjust=False,
                 rng=5167+i,steps=1680) for i,scene in enumerate(scenes) for kind in rng.sample(KINDS,3)]

def trial(i):
    from approach_confirm import build_policy,run
    from frontier_chain import Chain
    from heading_trace import Record
    from night_chain_policy import install
    assert allowed(ROOT)
    spec=read(ROOT/'plan.json')[i]
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    folder.mkdir(parents=True)
    seed_all(spec['rng'],live=True)
    p,step=build_policy('guardedC68',0,[dict(spec['reference'])])
    assert step==13832 and spec['mode']=='reference' and not spec['adjust']
    attach(p.spatial,spec['variant'],spec['weights'])
    install(p,'control')
    agent=Chain(p)
    tap=Fingerprint(agent)
    rec=Record(tap)
    wrapped=First(rec,folder)
    print('FROM RESET',spec['scene'],i,spec['variant'],flush=True)
    seed_all(spec['rng'],live=True)
    result=run(wrapped,folder/'run',4,spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(folder/'robot.npz',4)
    save(folder/'fingerprint.json',tap.rows)
    save(folder/'model.json',dict(transfer=p.transfer,phase=p.transition,guard=p.guard.audit,settled=p.guard.log))
    save(folder/'sponge-interventions.json',p.finish.sponge.audit)
    audit(folder,spec,result,p,agent,step,None,[])

def check():
    rows=plan()
    assert len(rows)==24 and len(set(x['scene'] for x in rows))==8
    for i in range(8):
        a=rows[i*3:(i+1)*3]
        assert set(r['variant'] for r in a)==set(KINDS)
        assert len(set(r['scene'] for r in a))==len(set(r['rng'] for r in a))==1
        print(a[0]['scene'],a[0]['cohort'],[r['variant'] for r in a])
    for kind in KINDS:
        nets=load(kind,members(kind),'cpu')
        for m,z in nets:
            y,ph,h=m(torch.zeros(1,3,60,80),torch.zeros(1,402),torch.zeros(1,14))
            assert torch.isfinite(y).all() and y.shape==(1,4,24)
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/'job.id').exists()
    save(ROOT/'plan.json',rows)
    print('CPU checks passed')
if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    else:trial(int(os.environ['SLURM_ARRAY_TASK_ID']))

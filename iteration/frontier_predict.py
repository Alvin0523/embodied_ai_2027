"""Frozen assisted intervention comparison. Training targets are read only after a rollout.
Rim observations stop at the decision to open. Never mix shared scenes between groups.
The A18 original outcomes were inspected, so this is a development comparison.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from packing_variants import shift_xy
from packing_replay import ROOT,recorded
from confirm_watch import read,atomic
from phase_seating_manifest import geometry
F=ROOT/'F19'
def rows(stage):
    out={}
    for path in sorted((ROOT/stage).glob('*-*/result.json')):
        r=read(path)
        k=r['key'],r['mode']
        assert k not in out
        trace=path.with_name('packing.jsonl')
        g=geometry(trace,round(r['release']*50),r)
        out[k]=dict(stable=g['stable_at_2s'],z=g['rim_clearance_mm_at_2s'],seed=r['seed'],
                    point=bool(r['placement'] and r['credit']<=r['release']+2))
    return out
def features(rim):
    # Only camera-derived residuals, estimated depth, wrist motion and candidate correction.
    z=rim[-3:]
    delta=z[-1,1:3]-z[-1,3:5]
    shift=shift_xy(z,'fine')
    return 1000*np.r_[np.linalg.norm(delta),z[-1,15],z[-1,11]-z[-2,11],shift]
def inputs(k):
    path,r,t,_=recorded(k)
    z=np.load(path.parent/'rim.npy')
    assert z[-1,0]==t-r['grasp_tick'] and (np.diff(z[:,0])>0).all()
    return features(z),r['scene_seed']
def predict():
    train={**rows('A16'),**rows('A17')}
    keys=sorted(k for k,m in train if m=='audit')
    group={train[k,'audit']['seed'] for k in keys}
    assert len(group)==len(keys)==12
    for k in keys:assert inputs(k)[1]==train[k,'audit']['seed']==train[k,'fine']['seed']
    x=np.stack([inputs(k)[0] for k in keys])
    y=np.array([train[k,'fine']['z']-train[k,'audit']['z'] for k in keys]).clip(-10,10)
    mu=x.mean(0);sd=x.std(0).clip(.5)
    a=(x-mu)/sd
    beta=np.linalg.solve(a.T@a+12*np.eye(a.shape[1]),a.T@(y-y.mean()))
    test={}
    for r in read(ROOT/'A18'/'plan.json'):
        k=r['key']
        h,scene=inputs(k)
        assert scene not in group and k not in test
        gain=float(((h-mu)/sd)@beta+y.mean())
        test[k]=dict(seed=scene,predicted_delta_mm=round(gain,6),action='fine' if gain>1 else 'audit')
    assert len(test)==10 and len({r['seed'] for r in test.values()})==8
    p=dict(train=keys,fit='ridge 12 on within-source two-second clearance changes clipped at 10 mm. Fine if predicted gain exceeds 1 mm.',
           mean=mu.tolist(),std=sd.tolist(),coef=beta.tolist(),intercept=y.mean(),predictions=test,
           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    F.mkdir(exist_ok=True)
    path=F/'prediction.json'
    if path.exists():assert read(path)==p
    else:
        assert not (F/'job.id').exists()
        with path.open('x') as stream:json.dump(p,stream,indent=2,allow_nan=False)
    print(test)
def evaluate():
    selected=read(F/'prediction.json')
    assert selected['code_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    y=rows('A18');other=rows('F19')
    assert len(other)==20 and len(y)==10
    y.update(other)
    data={}
    for k,r in selected['predictions'].items():
        trio=[y[k,m] for m in ('audit','settle','fine')]
        assert all(q['seed']==r['seed'] for q in trio)
        data[k]=dict(zip(('audit','settle','fine'),trio),policy=y[k,r['action']])
    out={}
    for m in ('audit','settle','fine','policy'):
        gains=set();losses=set();scenes={}
        for a in data.values():
            r=a[m];b=a['audit']
            if r['stable'] and not b['stable']:gains.add(r['seed'])
            if b['stable'] and not r['stable']:losses.add(r['seed'])
            scenes.setdefault(r['seed'],[]).append(r['stable'])
        out[m]=dict(stable=sum(r[m]['stable'] for r in data.values()),after_release=sum(r[m]['point'] for r in data.values()),
                    won_scenes=sorted(gains),lost_scenes=sorted(losses),
                    mean_by_scene=float(np.mean([np.mean(v) for v in scenes.values()])))
    atomic(F/'evaluation.json',json.dumps(dict(counts=out,trials=data),indent=2))
    print(out)
if __name__=='__main__':{'freeze':predict,'evaluate':evaluate}[sys.argv[1]]()

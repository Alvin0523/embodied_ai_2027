"""Build correction candidates from paired simulator trials. Never read this data in a live policy."""
import json,hashlib
import numpy as np
from pathlib import Path
from frontier_predict import rows,inputs,ROOT,recorded,atomic
from packing_variants import adjust
from confirm_watch import read,stamp,O
from mv_report import note
R=Path('out/recheck')
B=R/'intent-teacher'
B.mkdir(exist_ok=True)
def save_pair(name,payload,info):
    p=B/(name+'.npz')
    if not p.exists():
        tmp=B/(name+'.pending.npz')
        np.savez_compressed(tmp,**payload)
        tmp.replace(p)
    with np.load(p) as pack:
        assert set(pack.files)==set(payload)
        assert all(np.array_equal(pack[k],v) for k,v in payload.items())
    return dict(**info,archive=str(p.resolve()))
def rescue(k,stage):
    # Verify the actual action prefix in the two simulators. A matching seed
    # alone is insufficient. Corrections are supervised only at the decision.
    paths={}
    for f in (ROOT/stage).glob('*-*/result.json'):
        r=read(f)
        if r['key']==k:paths[r['mode']]=f.parent
    def sent(mode):
        with next(paths[mode].rglob('events.jsonl')).open() as src:
            return np.asarray([e['values'] for e in map(json.loads,src) if e['type']=='action'],np.float32)
    a,b=sent('audit'),sent('fine')
    src,meta,t,orig=recorded(k)
    assert np.array_equal(a[:t],b[:t]) and np.allclose(a,orig,atol=1e-5)
    assert np.allclose(adjust(src,meta,t,orig,'fine'),b,atol=1e-5)
    assert a[t,15]>0 and (b[t:t+24,15]<0).all() and b[t+24,15]>0
    rim=np.load(src.parent/'rim.npy')[-3:]
    assert rim[-1,0]==t-meta['grasp_tick']
    delta=b[t+23,7:9]-b[t-1,7:9]
    assert np.linalg.norm(delta)<.00901
    data=dict(rim=rim,previous=a[t-4:t],original=a[t:t+4],correction=b[t:t+28])
    return save_pair(k,data,dict(source=k,stage=stage,scene=meta['scene_seed'],tick=t,
         change_mm=(delta*1000).tolist(),hold_seconds=.48,kind='assisted placement recovery',
         prefix_sha256=hashlib.sha256(a[:t].tobytes()).hexdigest()))
def packing():
    tr={**rows('A16'),**rows('A17')}
    dev={**rows('A18'),**rows('F19')}
    assert not {r['seed'] for r in tr.values()} & {r['seed'] for r in dev.values()}
    saved=[]
    def analyze(d,train):
        counts=dict(pairs=0,original_physical=0,corrected_physical=0,original_points=0,corrected_points=0)
        for k,m in sorted(d):
            if m!='fine' or (k,'audit') not in d:continue
            a,b=d[k,'audit'],d[k,m]
            assert a['seed']==b['seed']
            counts['pairs']+=1
            counts['original_physical']+=a['stable']; counts['corrected_physical']+=b['stable']
            counts['original_points']+=a['point']; counts['corrected_points']+=b['point']
            if train and not a['stable'] and not a['point'] and b['stable'] and b['point']:
                stage='A16' if (k,m) in rows('A16') else 'A17'
                saved.append(rescue(k,stage))
        return counts
    a=analyze(tr,True);b=analyze(dev,False)
    return a,b,saved
def contacts():
    live=R/'intent-contact'
    status=[]
    for p in sorted(live.glob('[0-9]*/*/summary.json')):
        n=p.parent.name
        old=R/'frontier-retry'/'93207'/n
        base=read(old/'summary.json')
        trial=read(p)
        assert base['scene']==trial['scene'] and base['cut']==trial['cut']
        case=dict(scene=trial['scene'],held=trial['measured_hold'],prior_hold=base['measured_hold'],
                  change_verified=False)
        status.append(case)
        q=p.parent/'request.npz'
        if base['measured_hold'] or not all([trial['valid_prefix'],base['valid_prefix'],trial['measured_hold'],q.exists()]):continue
        with np.load(q) as pack:info=dict(pack)
        t=trial['close']
        if t is None or trial['physics']['longest_lift_s']<1.:continue
        with np.load(old/'trace.npz') as d:before=d['cmd']
        with np.load(p.parent/'trace.npz') as d:after=d['cmd']
        if not np.allclose(before[:t],after[:t],atol=1e-5,rtol=0):continue
        if not (before[t,15]>0 and after[t,15]<0):continue
        assert np.array_equal(info['ticks'],np.arange(t-8,t+1,4))
        assert np.allclose(after[t],info['issued']) and info['unforced'][-1,15]>0
        assert np.isfinite(info['joints']).all() and len(np.unique(info['wrist_gray'],axis=0))==3
        case.update(save_pair('replace-'+p.parent.parent.name+'-'+n,info,dict(change_verified=True,
             tick=t,source=str(p),kind='assisted replacement close')))
    return status
def refresh():
    tr,dev,labels=packing()
    status=contacts()
    report=dict(train=tr,development=dev,packing_recoveries=labels,contact=status,
                scope='Candidates for review. No online model update, no live outcome input.')
    s=json.dumps(report,indent=2,allow_nan=False)
    out=B/'evidence.json'
    if not out.exists() or out.read_text()!=s:
        atomic(out,s)
        note('verified-teacher-'+hashlib.sha256(s.encode()).hexdigest()[:14],
            f"Matched corrections in local simulation, [report]({out.resolve()}). Initial 12 releases yielded {len(labels)} verified rescue(s). Dev fine adjustments physically stable {dev['corrected_physical']}/{dev['pairs']} vs {dev['original_physical']}/{dev['pairs']} without. Keep those scenes separate. Replacement rescue labels {sum(r['change_verified'] for r in status)}. No automatic promotion.")
    return report
if __name__=='__main__':print(refresh())

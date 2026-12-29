"""Freeze the registered one-update actor. Validation has no refitting step."""
import fcntl,json,hashlib,random
from pathlib import Path
from collections import Counter
import numpy as np
from feedback_contact_learn import (collect,R,H,CODE,FEATURES,digest,read,summary,fit)
from confirm_watch import atomic,stamp

POLICY=R/'actor-v1.json'
TRIALS=['rl-wall-a','rl-wall-b']
PROBE='rl-wall-eval'
def prepared(spec,data,pins):
    # Keep missed approaches in the collection ledger. No invented outcomes.
    if len(data)!=48 or any('pair'not in r for r in data):
        raise ValueError('Waiting for all 24 complete training pairs')
    assert len(set(v['start']for v in spec['training']))==24
    assert Counter((d['pair'],d['assigned'])for d in data)==Counter(
             (i,a)for i in range(24)for a in (0,1))
    assert all(d['status']in ('decision','no free approach','credited before choice')for d in data)
    rows,details=summary(data)
    if not rows or not all(v[1]>0 for v in details)or not any(v['delivered_mm']>0 for v in rows):
        raise ValueError('No sampled contrast available')
    w=fit(rows)
    if not np.any(w)or w[0]+np.abs(w[1:]).sum()<=0.:
        raise ValueError('Frozen actor cannot request any shift. Keep reference')
    raw=json.dumps(data,allow_nan=False,sort_keys=True).encode()
    return dict(weights=w.tolist(),features=list(FEATURES),register=CODE,source=pins,
                observations=hashlib.sha256(raw).hexdigest(),training_decisions=len(rows),
                contrast='learned allowance versus zero allowance with identical pressure safeguards',
                primary='paired total over all 12 starts including no activation, 13 points each',
                secondary='number of credited Y+ walls, full finishes and actual shifts',
                flags='unsupported and premature disqualify promotion')

def freeze():
    from feedback_contact_restart import collect
    assert digest(R/'registered.json')==CODE
    spec=read(R/'registered.json')
    data=collect(TRIALS[0],spec['training'][:24])+collect(TRIALS[1],spec['training'][24:])
    print('Completed',sum('pair'in d for d in data),'of 48')
    if len(data)!=48 or any('pair'not in d for d in data):return
    pins={tag:digest(H/tag/'sources.json')for tag in TRIALS}
    a=prepared(spec,data,pins)
    pins_actor={'iteration/'+name+'.py'for name in ('feedback_lateral_choice','feedback_contact_learn',
        'feedback_contact_control','feedback_pressure_window','hybrid_chain','feedback_wipe')}
    assert pins[TRIALS[0]]=='aba70f2e11765d81d299d6736b5ffb91c364e9cdb470171b1c7c5a6679c31330'
    ref=read(H/TRIALS[0]/'sources.json')
    for tag in TRIALS:
        manifest=read(H/tag/'sources.json')
        assert all(manifest[k]==ref[k]for k in pins_actor)
        assert all(manifest[k]==v for k,v in ref.items()if not k.endswith('/plan.json'))
        assert manifest['iteration/feedback_contact_learn.py']==digest(Path('iteration/feedback_contact_learn.py'))
    with (R/'actor.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if POLICY.exists():
            assert read(POLICY)==a
        else:atomic(POLICY,json.dumps(a,indent=2,sort_keys=True))
    print(stamp(),digest(POLICY),a['weights'])

def panel(source,actor,spec):
    assert actor['register']==CODE and actor['features']==list(FEATURES)
    assert len(spec['probe'])==len(set(spec['probe']))==12
    assert set(spec['probe']).isdisjoint(spec['excluded'])
    assert set(spec['probe']).isdisjoint(r['start'] for r in spec['training'])
    assert 'learn_draw'not in source and source['interface']=='participant'
    assert len(actor['weights'])==len(FEATURES) and np.isfinite(actor['weights']).all()
    order=random.Random(869783)
    rows=[]
    for pair,start in enumerate(spec['probe']):
        first=order.getrandbits(1)
        for k in (first,1-first):
            rows.append(dict(source,scene=start,wallctl='pressure_window',development_group='frozen_residual',
                    probe_pair=pair,probe_arm=k,probe_weights=list(actor['weights'])if k else [0.]*len(FEATURES)))
    return rows

def validation(source):
    assert digest(R/'registered.json')==CODE
    a=read(POLICY)
    assert a['source']=={tag:digest(H/tag/'sources.json')for tag in TRIALS}
    return panel(source,a,read(R/'registered.json'))

if __name__=='__main__':freeze()

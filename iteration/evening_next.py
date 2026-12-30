"""Choose the next disjoint development batch using only completed trials."""
from collections import defaultdict
from evening_submit import BASE,submit,read,atomic,note,json
from evening_plans import enqueue
from phase_tracks import job
from pathlib import Path
from evening_budget import deadline
import time
def records(name):
    d=BASE/name
    jid=job(d)
    if not jid:return []
    return [(int(p.parent.name),read(p)) for p in sorted((d/jid).glob('*/summary.json'))]
def complete(name):
    d=BASE/name
    return (d/'plan.json').is_file() and len(records(name))==len(read(d/'plan.json'))
def identity(s):
    return s['reference']['approach'],s['mode'],s['adjust']
def spec(id,scene,steps):
    ref=read(BASE.parent/'phase-full/plan.json')['reference']
    return dict(reference=dict(ref,approach=id[0]),mode=id[1],adjust=id[2],scene=scene,steps=steps)
def rank(rows):
    # False permissions disqualify. Rank by verified physical milestones.
    if not rows or any(r['premature'] or r.get('unsupported') for r in rows):return None
    return tuple(sum(bool(v(r)) for r in rows)/len(rows) for v in (
        lambda r:r.get('retained_candidate'),lambda r:r.get('verified_sponge'),
        lambda r:r.get('verified_pack'),lambda r:r['verified_lift'] and r['carry'] is not None,
        lambda r:r['verified_lift'],lambda r:r['permission'] is not None and r['stable'] is not None,
        lambda r:r['stable'] is not None))
def leaders(name):
    plan=read(BASE/name/'plan.json')
    groups=defaultdict(list)
    for i,r in records(name):groups[identity(plan[i])].append(r)
    pairs=[(rank(g),key) for key,g in groups.items() if rank(g) is not None]
    return [k for _,k in sorted(pairs,key=lambda a:a[0],reverse=True)]
REF=('fusion2','reference',False)
MOTION=('motion0','reference',False)
def plan_next(name):
    if name=='compare':
        best=leaders('pickup')[:1]
        # Keep a matched incumbent and motion-history comparator.
        variants=[REF,MOTION]+best
        scenes=(5962,6361,6841,6427)
        steps=4800
    elif name=='generalize':
        variants=leaders('compare')[:2]
        scenes=(8031,3269,9534,2107,4183,5623,7061,8817)
        steps=4800
    elif name=='repeat':
        variants=leaders('generalize')[:2]
        # Estimate sensitivity to reset variation on identical scenes.
        scenes=(8031,3269,9534,2107,4183,5623,7061,8817)
        steps=4800
    elif name=='extended':
        groups=defaultdict(list)
        for trial in ('generalize','repeat'):
            plan=read(BASE/trial/'plan.json')
            for i,r in records(trial):groups[identity(plan[i])].append(r)
        valid=[(rank(g),k) for k,g in groups.items() if rank(g) is not None]
        variants=[max(valid,key=lambda x:x[0])[1]] if valid else []
        scenes=(9671,7621,2418,3541,6382,1978)
        steps=7200
    else:raise ValueError(name)
    return [spec(k,s,steps) for s in scenes for k in variants]
STAGES=['pickup','grasp','install','wipe','compare','generalize','repeat','extended']
def advance():
    for name in STAGES[:4]:
        if not job(BASE/name):enqueue(name)
    for prev,name in zip(['pickup','compare','generalize','repeat'],STAGES[4:]):
        if job(BASE/name):continue
        if not complete(prev):break
        plan=plan_next(name)
        if not plan:
            note('eve-excluded-'+prev,'No eligible candidate from '+prev+' after checking the timing of the lid and grasp permissions. No automatic override.')
            break
        submit(name,plan,cap=5,minutes=35 if name=='extended' else 25)
        break

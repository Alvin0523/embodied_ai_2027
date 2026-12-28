"""Budgeted curriculum diagnostics and independent confirmation after the paired controller runs."""
from active_progress import *
from slot_chains import lanes
from motion_slots import blocks
from confirm_watch import submit
import random,subprocess
F=D.parent
def sample():
    from collections import defaultdict
    # Freeze the original opener and paired pickup. Exclude other policy variants.
    h=defaultdict(list)
    for n in [29,30,31,32]:
        for r in done(st(n)).values():
            if r['aim']=='mv-paired' and r['approach']=='fusion2':
                h[r['scene_seed']].append(int('1b_lid_stable_open' in r['scores'] and not r['premature']))
    h={k:v for k,v in h.items() if len(v)>=2}
    assert len(h)>=4
    rows=[]
    for k,v in sorted(h.items()):
        p=sum(v)/len(v)
        rows.append(dict(seed=k,stable=sum(v),attempts=len(v),weight=.2+.8*4*p*(1-p)))
    rng=random.Random(193)
    pool=[v['seed'] for v in rows];weights=[v['weight'] for v in rows]
    draws=rng.choices(pool,weights,k=6)+rng.sample(pool,2)
    index=dict(cases=rows,draws=draws,source='C29-C32 spatial opener with predicted-future pickup only')
    atomic(O/'GalBot-curriculum.json',json.dumps(index,indent=2))
    return draws

def safe(items):
    return not any(v['premature'] or v.get('premature_sponge',False) for v in items)
def order(items):
    count,lid,permit,close,carry,drop,release,box,early=tally(items)
    assert count
    return (box/count,(carry-drop)/count,release/count,lid/count,permit/count)
def rank(batches):
    choices={}
    for i in batches:
        for v in done(st(i)).values():
            choices.setdefault(v['approach'],[]).append(v)
    scores={m:order(items) for m,items in choices.items() if len(items)>=8 and safe(items)}
    return sorted(scores,key=scores.get,reverse=True)
def free():
    jobs=queue()
    if any(blocks(j) and j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for j in jobs):return 0
    return lanes(jobs)
def wait(stage):
    while pending():
        if active(queue(),stage):time.sleep(12);continue
        rows=done(stage);n=len(read(S/(stage+'.json')))
        if len(rows)==n:return list(rows.values())
        if len(ids(stage))>=2:
            alert(stage+'-missing','Missing completed trials after retry. Check '+stage+' before using these results.')
            return None
        slots=free()
        if slots:
            missing=sorted(set(range(n))-set(rows))
            submit(stage,missing,slots,retry=True)
        time.sleep(10)
    return None
def start(n,methods,seeds,why):
    s=st(n);assert len(seeds)==8 and len(methods)==2 and len(set(methods))==2
    template=read(S/'guardedC30.json')[0]
    plan=[dict(template,approach=m,scene_seed=i) for m in methods for i in seeds]
    if not ids(s):
        while pending():
            if free()>0:break
            time.sleep(8)
        else:return False
        if not pending() or free()<1:return False
        job=launch(s,plan)
        note('adaptive-'+s,f'{s} job {job}. {why} Compare {names[methods[0]]} and {names[methods[1]]} with identical paired pickup, settling checks and packing feedback. Starts {seeds}.')
    assert plan==read(S/(s+'.json'))
    items=wait(s)
    if items is None:return False
    for m in methods:
        sub=[v for v in items if v['approach']==m]
        q=tally(sub)
        note(s+'-'+m,f'{s}, {names[m]}. Stable lids {q[1]}/{q[0]}, carry starts {q[4]}, detected slips {q[5]}, releases {q[6]}, verified placements {q[7]}, early permissions {q[8]}.')
    return True
def unseen():
    old=set()
    for p in S.glob('guarded*.json'):
        z=read(p)
        if isinstance(z,list):
            old.update(v.get('scene_seed') for v in z if isinstance(v,dict) and v.get('stage') is None and p.stem != st(51) and p.stem not in [st(i) for i in range(35,50)])
    return random.Random(6241).sample([n for n in range(7600,10001) if n not in old],96)
def run():
    z=sample()
    fresh=unseen()
    note('adaptive-protocol',f'Freeze an eight-draw practice set from repeated C29–C32 starts. Six difficulty-weighted draws plus two uniform draws give {z}. No challenge scores or seeds enter policy input. The practice set is excluded from independent results. Confirm the history variants on eight new starts each and then freeze the top two openers for 32 more matched, previously unused starts. Rank by stable placements, retained carries, releases and lid stability. Exclude any method with early permission. This is a sampling adaptation, not an RL reproduction. [Sampling data]({O}/GalBot-curriculum.json)')
    while pending() and any(blocks(j) and j[1] in ('ct-check-guardedC33','ct-check-guardedC34','ct-check-guardedC42','tray-sponge-a7','tray-sponge-a8','tray-sponge-a9') for j in queue()):time.sleep(15)
    if not pending():return
    for i in [31,32,33,34]:
        if wait(st(i)) is None:return
    if not start(35,['motion0','motion2'],z,'Practice only. Test whether removing previous-command error avoids feedback drift.'):return
    if not start(36,['motion0','motion2'],fresh[:8],'Independent starts for both motion models without previous-command error.'):return
    if not start(37,['motion0','motion2'],fresh[8:16],'Second independent group to give every opener 16 comparison trials.'):return
    finalists=rank([31,32,33,34,36,37])[:2]
    if len(finalists)!=2:
        alert('opening-review','Fewer than two eligible openers. Review early permissions.');return
    for i in range(38,42):
        if not start(i,finalists,fresh[16+8*(i-38):24+8*(i-38)],'Locked comparison. No tuning on these starts.'):return
        if not safe(done(st(i)).values()):
            alert('frontier-early','Early permission in the independent comparison. Check interlock before further tests.');return
    for m in finalists:
        group=[v for i in range(38,42) for v in done(st(i)).values() if v['approach']==m]
        q=tally(group)
        note('confirm-'+m,f'Locked comparison for {names[m]} on 32 independent starts. {q[1]} stable openings and {q[7]} stable placements, with {q[8]} early permissions.')
    # Inspect the remaining failure distribution without reusing it for model selection.
    atomic(D/'frontier.finished',stamp())
    alert('frontier-reviewed','The independent comparison finished. Check GalBot-current.md and the sponge videos before promoting a policy.')
if __name__=='__main__':
    lock=open(D/'frontier.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:run();break
        except Exception:
            traceback.print_exc();alert('frontier-watch','Check multiview/logs/frontier.log. Retrying a transient scheduling error.')
            time.sleep(60)

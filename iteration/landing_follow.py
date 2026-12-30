"""Bounded model selection and independent confirmation. Never promote a policy or submit a result."""
from landing_queue import *
from grip_validation import candidate as grip
from collections import defaultdict
from landing_report import inspect_one
import numpy as np
def ranking(rows):
    assert rows and not any(x['premature'] for x in rows)
    return (sum(grip(x) for x in rows),
            sum(lift(x) and x['first_close'] is not None and x['last_grip'] for x in rows),
            sum(x['permit'] is not None for x in rows),
            sum(stable(x) for x in rows),
            sum('1a_lid_lifted_1cm' in x['scores'] for x in rows))
def compare(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['approach']].append(r)
    sets=[sorted(r['scene_seed'] for r in group) for group in groups.values()]
    assert sets and all(a==sets[0] for a in sets)
    scores={k:ranking(g) for k,g in groups.items()}
    return sorted(scores,key=scores.get,reverse=True),scores
def extend(stage,modes,seeds,why):
    rows=[]
    # Rotate slots so all models see all seed positions.
    ref=read(S/'verify.json')[0]
    for i in range(len(modes)):
        for j,seed in enumerate(seeds):
            m=modes[(i+j)%len(modes)]
            rows.append(dict(**{k:ref[k] for k in ['model','fit','hide']},approach=m,pickup='retain3' if m.endswith('_w3') else 'retain1',settled=True,limit=1200,scene_seed=seed))
    assert len(rows)<=32 and len({(r['scene_seed'],r['approach']) for r in rows})==len(rows)
    if not (S/(stage+'.json')).exists():spec(stage,rows)
    assert read(S/(stage+'.json'))==rows
    plan=read(L/'plan.json')
    if stage not in plan:
        atomic(L/'plan.json',json.dumps(plan+[stage]))
        print(stamp(),stage,modes,seeds,why,flush=True)
def top_up(jobs,plan):
    # If a preceding task was still exiting at submit time, restore capacity when it leaves.
    for s in plan:
        current=active(jobs,s)
        if not current or not any(j[2]=='PENDING' and 'ArrayTaskLimit' in j[4] for j in current):continue
        if any(j not in current and ('JobHeldUser' not in j[4]) for j in jobs):continue
        job=ids(s)[-1]
        if sum(t[-1] for t in current if t[2]=='RUNNING')>=8:continue
        assert all(t[1] in ('ct-check-'+s,s) and t[-1]==1 for t in current)
        if not (L/(job+'.throttle')).exists():
            try:
                shell('scontrol','update','JobId='+job,'ArrayTaskThrottle=8')
                atomic(L/(job+'.throttle'),stamp())
            except subprocess.SubprocessError:pass
def checked(s):
    a=done(s);need=read(S/(s+'.json'))
    assert len(a)==len(need)
    poses=defaultdict(list)
    for i,r in sorted(a.items()):
        assert all(r[k]==v for k,v in need[i].items()) and not r['premature']
        x=inspect_one(r)
        poses[x['seed']].append([x['yaw']]+x['wrist'])
    assert all(np.ptp(p,axis=0).max()<.002 for p in poses.values())
    assert len(set(tuple(v[0]) for v in poses.values()))==len(poses)
    return [a[k] for k in sorted(a)]
def advance():
    plan=read(L/'plan.json')
    jobs=queue()
    top_up(jobs,plan)
    if not (S/'guardedL03.id').exists():return True
    for name in plan:
        if name.startswith('land-'):continue
        a=done(name)
        if any(x['premature'] for x in a.values()):
            alert(name+'-lock','Early pickup authorisation. No promotion or further arrays.');return False
        if len(a)!=len(read(S/(name+'.json'))):
            if len(ids(name))==2 and not active(jobs,name):return False
            return True
    last=plan[-1]
    if last=='guardedL03':
        initial=checked('guardedL01')+checked('guardedL02')+checked('guardedL03')
        ranked,scores=compare(initial)
        role,s=compare(checked('guardedL04'))
        # A second matched test checks left-hand preference beyond the two screening starts.
        testers=[r for r in role if s[r][3]>0][:2]
        if not testers: testers=role[:1]
        extend('guardedL05',testers,[2671,2729,2837,2963,3019,3167],dict(initial=scores,left=s))
    elif last=='guardedL05':
        short=checked(last)
        picked={r['approach'] for r in short}
        a=short+[r for r in checked('guardedL04') if r['approach'] in picked]
        a+=checked('guardedL01')+checked('guardedL02')+checked('guardedL03')
        ranked,scores=compare(a)
        if not scores[ranked[0]][2]:
            alert('land-no-grip','No pickup authorisations. Review poses before further testing.');return False
        finalists=[ranked[0],ranked[0]+'_w3',ranked[1],ranked[1]+'_w3']
        extend('guardedL06',finalists,[3259,3373,3461,3581],scores)
    elif last=='guardedL06':
        ranked,scores=compare(checked(last))
        # Include the original approach on the same new starts as a control.
        extend('guardedL07',[ranked[0],'direct'],[3637,3761,3889,3989,4093,4211,4337,4421],scores)
    elif last=='guardedL07':
        ranked,scores=compare(checked(last))
        atomic(O/'GalBot-spatial-final.json',json.dumps(dict(checked=stamp(),metrics=['grip_review_candidate','lift_close_and_finish_closed','pickup_enabled','stable','lid_moved'],counts=scores,ready_for_camera_review=True),indent=2))
        print(stamp(),'Independent trials complete. Review recordings.',scores,flush=True)
        return False
    return True
if __name__=='__main__':
    lock=open(L/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=0
    while not stopped() and not (L/'STOP').exists():
        try:
            if not advance():break
            failures=0
        except Exception:
            traceback.print_exc();failures+=1
            if failures>=3:
                alert('landing-follow','Follow-up requires inspection. See out/landing/logs/follow.log.');break
        time.sleep(8)

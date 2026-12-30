"""Bounded paired trials, then recheck the most promising configuration on unseen starts."""
from carry_submit import *
from carry_report import audit
def status(text):
    print(stamp(),text,flush=True)
    atomic(R/'status',text)
def rank(a):
    return (sum('3_part_in_box_stable' in r['scores'] and r.get('release_tick') is not None for r in a),
            sum(lift(r) and r.get('release_tick') is not None for r in a),
            sum(lift(r) and r.get('carry_tick') is not None for r in a))
def build(n,a):
    # Matched carry policies. No demo commands, scene state, or reward enter inference.
    if n==2:
        return [dict(r,carry_pair=p,pickup=pickup) for p in (3,1) for r,pickup in zip(
            rows([('aligned',42),('aligned',42),('fusion2',2447),('fusion2',2963)],1560),
            ['retain1','smooth1','retain1','retain1'])]
    if n==3:
        return [dict(r,carry_pair=p) for p in (3,1) for r in rows([('fusion2',3373),('fusion2',3461),('fusion2',3581),('fusion2',3637)],1560)]
    ranking={p:rank([r for r in a if r['carry_pair']==p]) for p in (3,1)}
    best=max(ranking,key=ranking.get)
    print('Placement, release with lift, carry with lift',ranking,flush=True)
    if n==4:
        return [dict(r,carry_pair=best,pickup=w) for w in ('retain1','retain3') for r in rows(
            [('fusion2'+('_w3' if w=='retain3' else ''),v) for v in [2447,2539,2963,3329]],1560)]
    if n==5:
        return [dict(r,carry_pair=best) for r in rows([('fusion2',v) for v in [3761,3889,3989,4093,4211,4337,4421,4493]],1680)]
def run():
    a=[]
    for n in range(1,6):
        s=f'guardedC{n:02d}'
        x=done(s)
        if any(r['premature'] for r in x.values()):
            status('Paused after an early pickup signal in '+s)
            alert(s+'-lock','Camera check admitted pickup early. Inspect '+s)
            return False
        if not ids(s):
            if n==1:raise RuntimeError('Missing first trial group')
            if capacity()<8:return True
            if launch(s,build(n,a)):
                status('Running '+s+' from reset')
            return True
        if len(x)!=8:
            if active(queue(),s):return True
            if len(ids(s))<2:
                submit(s,sorted(set(range(8))-set(x)),capacity(),retry=True)
                return True
            status('Incomplete evaluation in '+s+' after retry')
            alert(s+'-missing','Inspect carry logs for '+s)
            return False
        for i,v in x.items():
            p=R/'logs'/f'audit-{s}-{i}.json'
            if p.exists():assert not read(p)['early']
            else:audit(v)
        a.extend(x.values())
    status('Paired tests complete. Review the placement videos.' if rank(a)[0] else 'Tests complete. No verified stable placement yet.')
    atomic(R/'FINISHED',stamp())
    return False
if __name__=='__main__':
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=0
    while not stopped() and not (R/'STOP').exists():
        try:
            if not run():break
            failures=0
        except Exception:
            failures+=1
            traceback.print_exc()
            if failures>=3:
                status('Monitor needs inspection. See the follow log.')
                alert('carry-follow','Inspect out/carry/logs/follow.log')
                break
        time.sleep(5)

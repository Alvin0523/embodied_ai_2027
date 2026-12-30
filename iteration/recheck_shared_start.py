"""Evaluate both pickup controllers at every authorized C53 handoff. Assisted only."""
from wipe_next import *
from mv_report import retained,recovered
import hashlib,numpy as np
base=Path('out/recheck/shared_start')
def pairs():
    rows=done(st(53))
    assert len(rows)==16 and safe(rows.values())
    plan=[]
    for k,v in sorted(rows.items()):
        if v['permit'] is None:continue
        folder=next((S/st(53)).glob(f'{k}-*/summary.json')).parent
        n=v['permit']
        with np.load(folder/'trace.npz') as z:cmd=z['cmd'][:n]
        assert n%4==0 and cmd.shape==(n,20) and (cmd[:,15]>0).all()
        assert v['scores']['1b_lid_stable_open']<=n/50
        case=dict(source=str(folder/'trace.npz'),seed=v['scene_seed'],cut=n,prefix_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(),parent_k=k)
        for mode in ('direct','paired'):plan.append(dict(case,mode=mode))
    assert len(plan)==10 and len({a['seed'] for a in plan})==4
    return plan
def write(plan,job):
    rows={}
    for f in sorted(base.glob('??-*/summary.json')):
        v=read(f)
        assert plan[v['trial']].items()<=v.items()
        v['retained']=retained(v,f.parent)
        v['recovered']=recovered(v,f.parent)
        rows[v['trial']]=v
    joint=[i for i in range(0,len(plan),2) if all(k in rows and rows[k]['valid'] and rows[k]['permit'] is not None for k in (i,i+1))]
    scores=[sum(rows[i+j]['retained'] for i in joint) for j in (0,1)]
    msg=['# Pickup from the same recorded openings','',f'{stamp()} · {len(rows)}/10 complete · Job {job} · [Autonomous trials](GalBot-intent-reset.md) · [Decision log](../log.md)','',
          'These are assisted trials. Replay the commands through the start of a valid pickup opportunity. Each model then runs on live feedback for 21.6 s. Use all five handoffs from C53 over four positions. Scene 6841 contributes two different approaches. A wrist mismatch over 30 mm, missing settled lid or premature permission invalidates a replay. A lift credit by itself cannot establish retention. The hold check requires raised and loaded fingers through the end. Camera appearance may vary.',
          '',f'Both models received valid opportunities in {len(joint)}/5 pairs so far. Retained original grasps on those pairs were {scores[0]} for direct and {scores[1]} for paired. Count recoveries separately.','',
          '| Source | Scene | Model | Valid | Wrist drift mm | Allowed | Closed | Lift credit | Retained | Recovered |','|---|---|---|---|---|---|---|---|---|---|']
    for k,m in enumerate(plan):
        v=rows.get(k);a=[m['parent_k'],m['seed'],m['mode']]
        a+=([v['valid'],v['drift_mm'],v['permit'] is not None,v['first_close'] is not None,v['rise'],v['retained'],v['recovered']] if v else ['Pending']+['—']*6)
        msg.append('| '+' | '.join(map(str,a))+' |')
    atomic(O/'GalBot-shared-start.md','\n'.join(msg)+'\n')
    if len(rows)==10:
        note('c53-shared-summary',msg[6]+' [Full assisted table]('+str(O/'GalBot-shared-start.md')+'). No automatic promotion.')
        return True
    return False
def monitor():
    base.mkdir(exist_ok=True)
    plan=pairs()
    if not (base/'job.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            workers=min(4,lanes(queue()))
            assert workers>0 and alive()
            atomic(base/'plan.json',json.dumps(plan,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=20','--gres=gpu:1',f'--array=0-4%{workers}','-J','ct-shared-start','-o',str(base/'%A-%a.log'),'pilot/recheck-shared-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(base/'job.id',job)
            note('c53-shared',f'Job {job}. Only one of eight C53 scenes gave both models permission. Isolate pickup from the opener by using every prior valid C53 permission as an assisted start for both pickup models. Five starts, four scenes. No full-episode scores or automatic promotion. [Table]('+str(O/'GalBot-shared-start.md')+').')
            print(stamp(),job,workers,flush=True)
    assert read(base/'plan.json')==plan
    job=(base/'job.id').read_text().strip()
    while pending():
        if write(plan,job):return
        if not any(j[0].split('_')[0]==job for j in queue()):
            time.sleep(10)
            if not write(plan,job):alert('c53-shared-incomplete','Review the assisted pickup comparisons for incomplete trials.')
            return
        time.sleep(18)
if __name__=='__main__':
    if len(sys.argv)==2:
        from mv_eval import trial
        trial(int(sys.argv[1]),base/'plan.json',base)
    else:
        lock=open(D/'shared-start.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        monitor()

"""Expand the wipe lane into released capacity. Reserve the opening lane only as its predecessor exits."""
from mv_frontier import *
from shared_slots import throttle
W=Path('out/wipe')
def arrange():
    prior=ids(st(49))[0];assert prior=='89262'
    while pending() and (W/'w5.id').exists():
        jobs=queue()
        wid=(W/'w5.id').read_text().strip()
        if any(j[1]=='wipe-live-w3' for j in jobs):time.sleep(8);continue
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=queue()
            pending_wipe=[j for j in jobs if j[0].startswith(wid+'_') and j[2]=='PENDING']
            if pending_wipe and lanes(jobs)>=1 and throttle(wid,pending_wipe[0][0])==1:
                shell('scontrol','update','JobId='+wid,'ArrayTaskThrottle=2')
                note('speed-w5','W3 finished. Return the second released slot to W5. Keep C49 at two GPUs and keep four slots for the other project.')
        break
    if not pending():return
    scores=[read(Path('out/landing/models')/f'land-motion-{k}.json') for k in [0,1,8,9]]
    for j in (0,1):
        a,b=scores[j],scores[j+2]
        assert a['config']==dict(b['config'],relative=False)
        assert b['config']['relative'] and all(b[k]<a[k] for k in ('dev_left_m','dev_right_m'))
    stage=st(50)
    old=set(unseen())
    for p in S.glob('guarded*.json'):
        if p.stem==stage:continue
        z=read(p)
        if isinstance(z,list):old.update(v.get('scene_seed') for v in z if isinstance(v,dict))
    seeds=random.Random(27127).sample([n for n in range(2100,7500) if n not in old],8)
    template=read(S/'guardedC30.json')[0]
    plan=[dict(template,approach=m,scene_seed=n,recheck=1+i//4) for m in ('motion0','motion4') for i,n in enumerate(seeds)]
    assert all(q['aim']=='mv-paired' and not q['enable_next'] for q in plan)
    # Keep the submission lock and account for predecessor slots exactly once.
    if not ids(stage):
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=queue()
            group=[j for j in jobs if j[0].split('_')[0]==prior]
            assert group and all(j[1]=='ct-check-guardedC49' and j[-1]==1 for j in group)
            assert lanes([j for j in jobs if j not in group])>=2 and pending()
            spec(stage,plan);assert read(S/(stage+'.json'))==plan
            (S/stage).mkdir(exist_ok=True)
            job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=25','--gres=gpu:1','--array=0-7%2','--dependency=afterany:'+prior,'--kill-on-invalid-dep=yes','-J','ct-check-'+stage,'-o',str(S/(stage+'-%A-%a.log')),'pilot/mv-matched.sh',stage).split(';')[0]
            assert job.isdigit();atomic(S/(stage+'.id'),job)
            note('relative-live',f'C50 job {job} follows C49 in the same two slots. Compare absolute and relative XYZ with all other history features and the pickup controller fixed. Two rounds of four matched fresh starts {seeds}. Both full relative fits improved wrist error. Ranking still uses placements, carries, openings and zero premature permissions.')
            print(stamp(),job,seeds,flush=True)
    items=wait(stage)
    if items is None:return
    for m in ('motion0','motion4'):
        q=tally([v for v in items if v['approach']==m])
        note('C50-'+m,f'C50 {m} had {q[1]} stable lids, {q[4]} carries and {q[7]} placements across {q[0]} starts with {q[8]} premature permissions.')
if __name__=='__main__':
    lock=open(D/'relative-schedule.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    arrange()

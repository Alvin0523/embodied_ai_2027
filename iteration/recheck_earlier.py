"""Check whether measured sponge compression helps maintain contact and withdrawal on one recorded grip."""
from wipe_next import *
def run():
    initial=read(W/'w9.json')[2]
    assert initial['pivot'] and initial['local_low'] and initial['zone']=='right'
    a=next(v for v in collect('w9') if v['trial']==2)
    assert a['valid'] and '4b_wipe_floor' in a['credited'] and a['lost']
    specs=[dict(initial,seed=k,dwell=True,unload=True,min_samples=6) for k in (0,1)]
    if not (W/'w12.id').exists():
        while alive() and lanes(queue())<1:time.sleep(7)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert lanes(queue())>=1 and alive()
            atomic(W/'w12.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=0','-J','wipe-live-w12','-o',str(W/'logs'/'w12-pair-%A-%a.log'),'pilot/recheck-w12-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w12.id',job)
            note('w12-dwell',f'W12 job {job} repeats both assisted W11 candidates after shortening the contact estimate to six consecutive positive measurements. This advances the earliest response by 160 ms. The simulator duration requirement and scoring stay unchanged. Both old candidates began slipping before their former eight-sample trigger. Count an early retreat with no floor point as a failure.')
            print(stamp(),job,flush=True)
    assert read(W/'w12.json')==specs
    job=(W/'w12.id').read_text().strip()
    while alive():
        out=collect('w12')
        msg=['# Assisted transfer · testing withdrawal after floor contact','',stamp()+' · Job '+job+' · [System](GalBot-final-plan.md) · [First assisted floor credit](GalBot-w9-2.mp4)','',
             'The controller estimates contact from measured wrist lag and finger deformation. Both controllers ease pressure and stop the base. The candidate returns to the previously measured clearance once six successive readings indicate contact. Two seeds use one assisted grip on 6361. The floor point must be earned after handoff and before any grip loss.','',
             '| Trial | Fit | Return enabled | Valid handoff | Pressure check | Withdrawal | Grip retained | Credited | Video |','|---|---|---|---|---|---|---|---|---|']
        for i,r in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            clip=O/f'GalBot-w12-{i}.mp4'
            if v:
                ok=v['valid'] and v['lost'] is None
                vals=[v['valid'],v['contact_index'] is not None,v.get('withdraw_index') is not None,ok,', '.join(v['credited']) or 'None',f'[Video]({clip.name})' if clip.exists() else 'Rendering']
                note('w12-check-'+str(i),f"W12-{i} valid {v['valid']}, held {ok}, feedback update {v['contact_index']}, withdrawal {v.get('withdraw_index')}, trusted contacts {v['credited']}.")
            else:vals=['Pending']+['—']*5
            msg.append('| '+' | '.join(map(str,[i,1911+r['seed'],r['unload'],*vals]))+' |')
        atomic(O/'GalBot-earlier-withdraw.md','\n'.join(msg)+'\n')
        if len(out)==2:
            if all((O/f'GalBot-w12-{i}.mp4').exists() for i in range(2)):break
        elif not any(j[0].split('_')[0]==job for j in queue()):
            alert('w12-partial','Inspect W12 completeness.');return
        time.sleep(18)
if __name__=='__main__':
    lock=open(W/'w12.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

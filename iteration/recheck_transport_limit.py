"""Check whether measured sponge compression helps maintain contact and withdrawal on one recorded grip."""
from wipe_next import *
def run():
    prior=collect('w13')
    assert len(prior)==2 and all(v['valid'] and v['lost'] is not None and v['contact_index'] is None for v in prior)
    cap=read(W/'transport-limit.json')['cap_m']
    assert .001<=cap<=.006
    specs=[dict(v,transport_limit=cap) for v in read(W/'w13.json')]
    if not (W/'w14.id').exists():
        while alive() and lanes(queue())<1:time.sleep(7)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert lanes(queue())>=1 and alive()
            atomic(W/'w14.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=0','-J','wipe-live-w14','-o',str(W/'logs'/'w14-pair-%A-%a.log'),'pilot/recheck-w14-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w14.id',job)
            note('w14-transfer',f'W14 job {job} repeats both failed W13 trials. Only change is a wrist XY command limit of {cap*1000:.2f} mm per update during transport away from the chamber. This is the pooled median of the first 16 updates of both W12 trials. Stop after these two. Keep the result separate from from-reset scores. [Monitor]('+str(O/'GalBot-transport-limit.md')+').')
            print(stamp(),job,flush=True)
    assert read(W/'w14.json')==specs
    job=(W/'w14.id').read_text().strip()
    while alive():
        out=collect('w14')
        msg=['# Assisted transfer · limiting lateral wrist motion','',stamp()+' · Job '+job+' · [System](GalBot-final-plan.md) · [First assisted floor credit](GalBot-w9-2.mp4)','',
             'The [previous trials](GalBot-other-grip.md) lost the sponge early. These two fits cap horizontal wrist movement while the target is more than 19 cm away. The limit is the median over the first 16 updates of both previous successes on the other grasp. No change to the base or load checks. Both controllers ease pressure and stop the base. The candidate returns to the previously measured clearance once six successive readings indicate contact. Both use the same recorded A7-4 grip on 6361. See [the first grip](GalBot-earlier-withdraw.md). A second grasp of this scene still cannot establish generalization to new scenes. The floor point must be earned after handoff and before any grip loss.','',
             '| Trial | Fit | Return enabled | Valid handoff | Pressure check | Withdrawal | Grip retained | Credited | Video |','|---|---|---|---|---|---|---|---|---|']
        for i,r in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            clip=O/f'GalBot-w14-{i}.mp4'
            if v:
                ok=v['valid'] and v['lost'] is None
                vals=[v['valid'],v['contact_index'] is not None,v.get('withdraw_index') is not None,ok,', '.join(v['credited']) or 'None',f'[Video]({clip.name})' if clip.exists() else 'Rendering']
                note('w14-check-'+str(i),f"W14-{i} valid {v['valid']}, held {ok}, feedback update {v['contact_index']}, withdrawal {v.get('withdraw_index')}, trusted contacts {v['credited']}.")
            else:vals=['Pending']+['—']*5
            msg.append('| '+' | '.join(map(str,[i,1911+r['seed'],r['unload'],*vals]))+' |')
        atomic(O/'GalBot-transport-limit.md','\n'.join(msg)+'\n')
        if len(out)==2:
            if all((O/f'GalBot-w14-{i}.mp4').exists() for i in range(2)):break
        elif not any(j[0].split('_')[0]==job for j in queue()):
            alert('w14-partial','Inspect W14 completeness.');return
        time.sleep(18)
if __name__=='__main__':
    lock=open(W/'w14.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

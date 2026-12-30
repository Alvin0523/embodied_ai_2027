"""Check whether measured sponge compression helps maintain contact and withdrawal on one recorded grip."""
from wipe_next import *
def run():
    earlier=collect('w12')
    assert len(earlier)==2 and all(v['valid'] and v['lost'] is None and '4b_wipe_floor' in v['credited'] and v.get('withdraw_index') is not None for v in earlier)
    other=read(W/'w10.json')[1]['source']
    specs=[dict(x,source=other) for x in read(W/'w12.json')]
    assert specs[0]['source']!=earlier[0]['source'] and len(specs)==2
    if not (W/'w13.id').exists():
        while alive() and lanes(queue())<1:time.sleep(7)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert lanes(queue())>=1 and alive()
            atomic(W/'w13.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=0','-J','wipe-live-w13','-o',str(W/'logs'/'w13-pair-%A-%a.log'),'pilot/recheck-w13-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w13.id',job)
            note('w13-transfer',f'W13 job {job} tests the same two W12 controllers on the other recorded grip A7-4 of scene 6361. This grip slipped during transport on W10. Use only assisted evidence. Stop if the grip fails before contacting the floor. No change to the official scorer.')
            print(stamp(),job,flush=True)
    assert read(W/'w13.json')==specs
    job=(W/'w13.id').read_text().strip()
    while alive():
        out=collect('w13')
        msg=['# Assisted transfer · testing the other grip','',stamp()+' · Job '+job+' · [System](GalBot-final-plan.md) · [First assisted floor credit](GalBot-w9-2.mp4)','',
             'The controller estimates contact from measured wrist lag and finger deformation. Both controllers ease pressure and stop the base. The candidate returns to the previously measured clearance once six successive readings indicate contact. Two seeds use the other recorded grasp on 6361. See [the first grip](GalBot-earlier-withdraw.md). A second grasp of this scene still cannot establish generalization to new scenes. The floor point must be earned after handoff and before any grip loss.','',
             '| Trial | Fit | Return enabled | Valid handoff | Pressure check | Withdrawal | Grip retained | Credited | Video |','|---|---|---|---|---|---|---|---|---|']
        for i,r in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            clip=O/f'GalBot-w13-{i}.mp4'
            if v:
                ok=v['valid'] and v['lost'] is None
                vals=[v['valid'],v['contact_index'] is not None,v.get('withdraw_index') is not None,ok,', '.join(v['credited']) or 'None',f'[Video]({clip.name})' if clip.exists() else 'Rendering']
                note('w13-check-'+str(i),f"W13-{i} valid {v['valid']}, held {ok}, feedback update {v['contact_index']}, withdrawal {v.get('withdraw_index')}, trusted contacts {v['credited']}.")
            else:vals=['Pending']+['—']*5
            msg.append('| '+' | '.join(map(str,[i,1911+r['seed'],r['unload'],*vals]))+' |')
        atomic(O/'GalBot-other-grip.md','\n'.join(msg)+'\n')
        if len(out)==2:
            if all((O/f'GalBot-w13-{i}.mp4').exists() for i in range(2)):break
        elif not any(j[0].split('_')[0]==job for j in queue()):
            alert('w13-partial','Inspect W13 completeness.');return
        time.sleep(18)
if __name__=='__main__':
    lock=open(W/'w13.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

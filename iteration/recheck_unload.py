"""Check whether measured sponge compression helps maintain contact and withdrawal on one recorded grip."""
from wipe_next import *
def run():
    initial=read(W/'w9.json')[2]
    assert initial['pivot'] and initial['local_low'] and initial['zone']=='right'
    a=next(v for v in collect('w9') if v['trial']==2)
    assert a['valid'] and '4b_wipe_floor' in a['credited'] and a['lost']
    specs=[dict(initial,seed=k,dwell=True,unload=enabled) for enabled in (False,True) for k in (0,1)]
    if not (W/'w11.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prior=ids(st(52))[0]
            jobs=queue();parents=[j for j in jobs if j[0] in (prior+'_4',prior+'_5')]
            assert len(parents)==2 and all(j[1]=='ct-check-guardedC52' and j[-1]==1 for j in parents)
            assert lanes([j for j in jobs if j not in parents])>=2 and alive()
            atomic(W/'w11.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=4-5%2','--dependency=aftercorr:'+prior,'--kill-on-invalid-dep=yes','-J','wipe-live-w11','-o',str(W/'logs'/'w11-pair-%A-%a.log'),'pilot/recheck-w11-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w11.id',job)
            note('w11-dwell',f'W11 job {job} starts as C52 workers 4 and 5 finish. Compare pressure relief alone with the same controller returning to the previous clearance after eight consecutive compression observations under load. On the W10-0 recording this condition first held at tick 2548, after the recorded floor contact and before slip. A simulated break in the readings suppressed it. Two seeds on the same recorded grip. No simulator event enters control. A credit without retained load cannot advance to a wall.')
            print(stamp(),job,flush=True)
    assert read(W/'w11.json')==specs
    job=(W/'w11.id').read_text().strip()
    while alive():
        out=collect('w11')
        msg=['# Assisted transfer · testing withdrawal after floor contact','',stamp()+' · Job '+job+' · [System](GalBot-final-plan.md) · [First assisted floor credit](GalBot-w9-2.mp4)','',
             'The controller estimates contact from measured wrist lag and finger deformation. Both controllers ease pressure and stop the base. The candidate returns to the previously measured clearance once eight successive readings indicate contact. Two seeds use one assisted grip on 6361. The floor point must be earned after handoff and before any grip loss.','',
             '| Trial | Fit | Return enabled | Valid handoff | Pressure check | Withdrawal | Grip retained | Credited | Video |','|---|---|---|---|---|---|---|---|---|']
        for i,r in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            clip=O/f'GalBot-w11-{i}.mp4'
            if v:
                ok=v['valid'] and v['lost'] is None
                vals=[v['valid'],v['contact_index'] is not None,v.get('withdraw_index') is not None,ok,', '.join(v['credited']) or 'None',f'[Video]({clip.name})' if clip.exists() else 'Rendering']
                note('w11-check-'+str(i),f"W11-{i} valid {v['valid']}, held {ok}, feedback update {v['contact_index']}, withdrawal {v.get('withdraw_index')}, trusted contacts {v['credited']}.")
            else:vals=['Pending']+['—']*5
            msg.append('| '+' | '.join(map(str,[i,1911+r['seed'],r['unload'],*vals]))+' |')
        atomic(O/'GalBot-withdraw.md','\n'.join(msg)+'\n')
        if len(out)==4:
            if all((O/f'GalBot-w11-{i}.mp4').exists() for i in range(4)):break
        elif not any(j[0].split('_')[0]==job for j in queue()):
            alert('w11-partial','Inspect W11 completeness.');return
        time.sleep(18)
if __name__=='__main__':
    lock=open(W/'w11.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

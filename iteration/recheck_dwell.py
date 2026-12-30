"""Check whether measured sponge compression helps maintain contact on two grips."""
from wipe_next import *
def run():
    initial=read(W/'w9.json')[2]
    assert initial['pivot'] and initial['local_low'] and initial['zone']=='right'
    a=next(v for v in collect('w9') if v['trial']==2)
    assert a['valid'] and '4b_wipe_floor' in a['credited'] and a['lost']
    scenes=read(W/'w1.json')
    specs=[dict(initial,source=scenes[i]['source'],dwell=True) for i in (0,2)]
    assert len(set(s['source'] for s in specs))==2
    if not (W/'w10.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert lanes(queue())>=1 and alive()
            atomic(W/'w10.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=0','-J','wipe-live-w10','-o',str(W/'logs'/'w10-pair-%A-%a.log'),'pilot/recheck-w10-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w10.id',job)
            note('w10-dwell',f'W10 job {job} uses one free GPU. Two different recorded sponge grips on the same scene. W9-2 confirmed a floor contact at 50.26 s while the grip was loaded. The finger reading first exceeded the loaded interval at 50.56 s. Loss confirmed at 50.80 s. Discard the 51.04 s wall award. W10 preserves the tilt and uses wrist lag plus grip deformation to reduce downward pressure and stop lateral motion. On the recorded W9-2 state, it first engaged at 49.84 s. No contact sensor, object pose or score is available to the controller. [W9 footage]('+str(O/'GalBot-w9-2.mp4')+')')
            print(stamp(),job,flush=True)
    assert read(W/'w10.json')==specs
    job=(W/'w10.id').read_text().strip()
    while alive():
        out=collect('w10')
        msg=['# Maintaining contact after the sponge reaches the floor','',stamp()+' · Job '+job+' · [System](GalBot-final-plan.md) · [First assisted floor credit](GalBot-w9-2.mp4)','',
             'The controller estimates contact from measured wrist lag and finger deformation. Once engaged it holds position, relieves some compression and stops the base. Both assisted grips are from the same scene. The floor point must be earned after handoff and before any grip loss.','',
             '| Trial | Recorded grip | Valid handoff | Engaged | Grip retained | Credited | Video |','|---|---|---|---|---|---|---|']
        for i,r in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            clip=O/f'GalBot-w10-{i}.mp4'
            if v:
                ok=v['valid'] and v['lost'] is None
                vals=[v['valid'],v['contact_index'] is not None,ok,', '.join(v['credited']) or 'None',f'[Video]({clip.name})' if clip.exists() else 'Rendering']
                note('w10-check-'+str(i),f"W10-{i} valid {v['valid']}, held {ok}, feedback update {v['contact_index']}, trusted contacts {v['credited']}.")
            else:vals=['Pending']+['—']*4
            msg.append('| '+' | '.join(map(str,[i,Path(r['source']).name,*vals]))+' |')
        atomic(O/'GalBot-dwell.md','\n'.join(msg)+'\n')
        if len(out)==2:
            if all((O/f'GalBot-w10-{i}.mp4').exists() for i in range(2)):break
        elif not any(j[0].split('_')[0]==job for j in queue()):
            alert('w10-partial','Inspect W10 completeness.');return
        time.sleep(18)
if __name__=='__main__':
    lock=open(W/'w10.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

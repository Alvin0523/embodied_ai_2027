"""Two learned floor workspaces with matched base fits under measured wrist feedback."""
from wipe_next import *
R=Path('out/recheck')
def run():
    prior=(W/'w6.id').read_text().strip()
    first=read(W/'w1.json')[0]
    h=read(R/'results'/'onpolicy-0.json')['high']
    rows=[dict(first,anchor='onpolicy',seed=k,clearance=h,zone=z,ticks=1320) for z in ['left','right'] for k in [0,1]]
    if not (W/'w7.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=queue();parents=[v for v in jobs if v[0].split('_')[0]==prior]
            assert {j[0] for j in parents}=={prior+'_2',prior+'_3'} and all(j[1]=='wipe-live-w6' and j[-1]==1 for j in parents)
            assert lanes([j for j in jobs if j not in parents])>=2 and alive()
            atomic(W/'w7.json',json.dumps(rows,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=2-3%2','--dependency=aftercorr:'+prior,'--kill-on-invalid-dep=yes','-J','wipe-live-w7','-o',str(W/'logs'/'w7-pair-%A-%a.log'),'pilot/recheck-w7-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w7.id',job)
            note('floor-side',f'W7 job {job} starts after each matching W6 worker exits, using the same two GPU slots. W6-0 and W6-1 retained the grip longer but lost load during descent. W6-0 shows the elevated center under the gripper. Job 89465 estimated left and right working regions around it from 135 and 126 training segments. Limit descent to the demonstration median of 7.89 mm per update and stop pushing down when the measured hand lags or the grip changes. Two seeds, one source grip and two side targets. No score or object coordinates reach the controller.')
            print(stamp(),job,flush=True)
    assert read(W/'w7.json')==rows
    job=(W/'w7.id').read_text().strip()
    while alive():
        output=collect('w7')
        lines=['# Assisted transfer toward the chamber floor','',stamp()+f' · Job {job} · [Plan](GalBot-final-plan.md) · [All trials](GalBot-current.md)','',
        'Both base models use the same recorded grip. The target is learned from low sponge positions in demonstrations, offset from the original grasp to avoid the raised center. The controller checks measured wrist lag and finger load. Count only live contact before a grip loss.','',
        '| Trial | Region | Seed | Handoff | Retained | Faces credited | Video |','|---|---|---:|---|---|---|---|']
        for i,r in enumerate(rows):
            v=next((a for a in output if a['trial']==i),None)
            clip=O/f'GalBot-w7-{i}.mp4'
            if v:
                assert v['zone']==r['zone'] and v['seed']==r['seed']
                vals=[v['valid'],v['valid'] and v['lost'] is None,', '.join(v['credited']) or 'None',f'[Clip]({clip.name})' if clip.exists() else 'Rendering']
                note('w7-outcome-'+str(i),f"W7-{i} toward {r['zone']}, seed {1911+r['seed']}. Valid handoff {v['valid']}, load lost at {v['lost']}, credited {v['credited']}.")
            else:vals=['Pending','—','—','—']
            lines.append('| '+' | '.join(map(str,[i,r['zone'],1911+r['seed'],*vals]))+' |')
        atomic(O/'GalBot-floor.md','\n'.join(lines)+'\n')
        if len(output)==4:
            if all((O/f'GalBot-w7-{i}.mp4').exists() for i in range(4)):
                note('w7-finish','Completed the assisted offset comparison. Review camera and load before selecting any controller. [Measured contacts]('+str(O/'GalBot-floor.md')+')')
                break
        elif not any(v[0].split('_')[0]==job for v in queue()):
            alert('w7-partial','An assisted offset pair failed. Inspect W7 logs before counting any missing trials.');break
        time.sleep(19)
if __name__=='__main__':
    lock=open(W/'w7.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

"""Two learned floor workspaces with matched base fits under measured wrist feedback."""
from wipe_next import *
R=Path('out/recheck')
def run():
    first=read(W/'w1.json')[0]
    h=read(R/'results'/'onpolicy-0.json')['high']
    rows=[dict(first,anchor='onpolicy',seed=k,clearance=h,zone=z,ticks=1320) for z in ['left','right'] for k in [0,1]]
    if not (W/'w8.id').exists():
        while alive() and lanes(queue())<1:time.sleep(6)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cap=min(2,lanes(queue()))
            assert cap>0 and alive()
            atomic(W/'w8.json',json.dumps(rows,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=6-7%'+str(cap),'-J','wipe-live-w8','-o',str(W/'logs'/'w8-pair-%A-%a.log'),'pilot/recheck-w8-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w8.id',job)
            note('floor-corrected',f'W8 job {job} uses up to {cap} free GPU slots. W7 had an invalid height limiter. W8 uses wrist and command in the same base frame and limits descent without adding upward commands. W6-0 shows the elevated center under the gripper. Job 89465 estimated left and right working regions around it from 135 and 126 training segments. Limit descent to the demonstration median of 7.89 mm per update and stop pushing down when the measured hand lags or the grip changes. Two seeds, one source grip and two side targets. No score or object coordinates reach the controller.')
            print(stamp(),job,flush=True)
    assert read(W/'w8.json')==rows
    job=(W/'w8.id').read_text().strip()
    while alive():
        output=collect('w8')
        lines=['# Corrected height control · assisted floor test','',stamp()+f' · Job {job} · [Plan](GalBot-final-plan.md) · [All trials](GalBot-current.md)','',
        'Both base models use the same recorded grip. The target is learned from low sponge positions in demonstrations, offset from the original grasp to avoid the raised center. The controller checks measured wrist lag and finger load. Count only live contact before a grip loss.','',
        '| Trial | Region | Seed | Handoff | Retained | Faces credited | Video |','|---|---|---:|---|---|---|---|']
        for i,r in enumerate(rows):
            v=next((a for a in output if a['trial']==i),None)
            clip=O/f'GalBot-w8-{i}.mp4'
            if v:
                assert v['zone']==r['zone'] and v['seed']==r['seed']
                vals=[v['valid'],v['valid'] and v['lost'] is None,', '.join(v['credited']) or 'None',f'[Clip]({clip.name})' if clip.exists() else 'Rendering']
                note('w8-outcome-'+str(i),f"W8-{i} toward {r['zone']}, seed {1911+r['seed']}. Valid handoff {v['valid']}, load lost at {v['lost']}, credited {v['credited']}.")
            else:vals=['Pending','—','—','—']
            lines.append('| '+' | '.join(map(str,[i,r['zone'],1911+r['seed'],*vals]))+' |')
        atomic(O/'GalBot-corrected-floor.md','\n'.join(lines)+'\n')
        if len(output)==4:
            if all((O/f'GalBot-w8-{i}.mp4').exists() for i in range(4)):
                note('w8-finish','Completed the assisted offset comparison. Review camera and load before selecting any controller. [Measured contacts]('+str(O/'GalBot-corrected-floor.md')+')')
                break
        elif not any(v[0].split('_')[0]==job for v in queue()):
            alert('w8-partial','An assisted offset pair failed. Inspect W8 logs before counting any missing trials.');break
        time.sleep(19)
if __name__=='__main__':
    lock=open(W/'w8.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

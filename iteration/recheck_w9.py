"""Two learned floor workspaces with matched base fits under measured wrist feedback."""
from wipe_next import *
R=Path('out/recheck')
def run():
    first=read(W/'w1.json')[0]
    h=read(R/'results'/'onpolicy-0.json')['high']
    rows=[dict(first,anchor='onpolicy',seed=k,clearance=h,zone='right',local_low=True,pivot=z,ticks=1320) for z in (False,True) for k in [0,1]]
    if not (W/'w9.id').exists():
        while alive() and lanes(queue())<2:time.sleep(6)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cap=min(2,lanes(queue()))
            assert cap==2 and alive()
            atomic(W/'w9.json',json.dumps(rows,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=6-7%'+str(cap),'-J','wipe-live-w9','-o',str(W/'logs'/'w9-pair-%A-%a.log'),'pilot/recheck-w9-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(W/'w9.id',job)
            note('pivot-submit',f'W9 job {job}. Compare retained pickup orientation against the low-work wrist direction fitted on 126 demonstration segments on the right. Match seeds and keep the rate and lag checks. Both arms convert demonstration tip height from the base to world coordinates before testing the gap. Conditions 0 and 1 keep the grasp angle, 2 and 3 pivot about the tip. Compare within W9 to isolate angle.')
            print(stamp(),job,flush=True)
    assert read(W/'w9.json')==rows
    job=(W/'w9.id').read_text().strip()
    follow=(W/'w9-retry.id').read_text().strip() if (W/'w9-retry.id').exists() else job
    while alive():
        output=collect('w9')
        lines=['# Assisted wipe · effect of wrist orientation','',stamp()+f' · Job {job} · Retry of trial 3 on {follow} · [Plan](GalBot-final-plan.md) · [All trials](GalBot-current.md)','',
        'Both fits start at the same replayed grasp on 6361, aim for the same right-side region, and use the same height conversion. The candidate pivots toward the typical wrist direction in the 126 right-side demonstration segments. The controller checks measured wrist lag and finger load. Count only live contact before a grip loss.','',
        '| Trial | Wrist angle | Seed | Handoff | Retained | Faces credited | Video |','|---|---|---:|---|---|---|---|']
        for i,r in enumerate(rows):
            v=next((a for a in output if a['trial']==i),None)
            clip=O/f'GalBot-w9-{i}.mp4'
            if v:
                assert v['zone']==r['zone'] and v['seed']==r['seed'] and v['pivot']==r['pivot']
                vals=[v['valid'],v['valid'] and v['lost'] is None,', '.join(v['credited']) or 'None',f'[Clip]({clip.name})' if clip.exists() else 'Rendering']
                note('w9-outcome-'+str(i),f"W9-{i} toward {r['zone']}, pivot {r['pivot']}, seed {1911+r['seed']}. Valid handoff {v['valid']}, load lost at {v['lost']}, credited {v['credited']}.")
            else:vals=['Pending','—','—','—']
            lines.append('| '+' | '.join(map(str,[i,'Demonstration' if r['pivot'] else 'Held fixed',1911+r['seed'],*vals]))+' |')
        atomic(O/'GalBot-pivot.md','\n'.join(lines)+'\n')
        if len(output)==4:
            if all((O/f'GalBot-w9-{i}.mp4').exists() for i in range(4)):
                note('w9-finish','Completed the assisted angle comparison. Review camera and load before selecting any controller. [Measured contacts]('+str(O/'GalBot-pivot.md')+')')
                break
        elif not any(v[0].split('_')[0]==follow for v in queue()):
            alert('w9-partial','An assisted wrist-angle pair failed. Inspect W9 logs before counting any missing trials.');break
        time.sleep(19)
if __name__=='__main__':
    lock=open(W/'w9.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

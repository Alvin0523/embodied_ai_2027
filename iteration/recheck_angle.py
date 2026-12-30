"""Paired tests from two verified releases for each fitted wrist correction."""
from wipe_next import *
def run():
    cases=[read(F/'a10.json')[0],read(F/'a7.json')[0]]
    specs=[dict(case,angle_seed=seed) for seed in [1911,1912] for case in cases]
    for case in cases:
        row=read(Path(case['src'])/'summary.json')
        assert placed(row) and not row.get('assisted') and row['scene_seed']==case['seed'] and not case['servo']
    if not (F/'a11.id').exists():
        while alive() and lanes(queue())<2:time.sleep(8)
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert lanes(queue())>=2 and alive()
            atomic(F/'a11.json',json.dumps(specs,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','16','--mem=118G','--time=25','--gres=gpu:1','--array=0-1%2','-J','tray-a11','-o',str(F/'logs'/'a11-pair-%A-%a.log'),'pilot/recheck-angle-pair.sh').split(';')[0]
            assert job.isdigit()
            atomic(F/'a11.id',job)
            note('a11-angle',f'Job {job}. The failed grasp on 3190 had a wrist image angle of −35 degrees, versus −3 and +3 on two earlier grips. Fit a late yaw correction using the measurable angle and joint feedback on two subsets of 703 training episodes. Validated on 45 other episodes. Keep the old grasp gate and require the wrist angle to be within the 90th percentile of training error. Compare 3190 and 6361 with both seeds after replay through release. No angle adjustment in the from-reset tests.')
            print(stamp(),job,flush=True)
    assert read(F/'a11.json')==specs
    job=(F/'a11.id').read_text().strip()
    while alive():
        out=[read(p) for p in sorted((F/'assisted').glob('a11-*/summary.json'))]
        txt=['# Sponge alignment from the wrist camera','',stamp()+f' · Job {job} · [Plan](GalBot-final-plan.md) · [3190 baseline](GalBot-3190.md) · [Empty grip](GalBot-sponge-a10-0.mp4)','',
        'After replay through a verified release, the robot must independently confirm seating before the next approach. The two training fits correct wrist yaw only when misaligned. The 90th percentile of the training deviation from the median angle was 15.77°. Every trial still needs a close, a lift and six elevated readings under load. Earlier reference results came from separate runs on the same releases. A single release per scene limits the comparison.','',
        '| Start | Fit | Valid | Early | Angle updates | Close tick | Grip test | Clip |','|---|---|---|---|---|---|---|---|']
        finished=0
        for i,s in enumerate(specs):
            v=next((a for a in out if a['trial']==i),None)
            if v:
                assert v['angle_seed']==s['angle_seed'] and v['scene']==s['seed']
                clip=O/f'GalBot-sponge-a11-{i}.mp4'
                if v['next_grip'] is not None and not clip.exists():
                    p=next((F/'assisted').glob(f'a11-{i}-*/summary.json')).parent
                    subprocess.run(['.train-env/bin/python','iteration/sponge_clip.py',str(p),str(O)],timeout=150)
                vals=[v['plausible_start'],v['early'],v['angle_updates'],v['next_grip'],v['sponge_evidence'],f'[Video]({clip.name})' if clip.exists() else '—']
                note('a11-result-'+str(i),f"A11-{i} start {s['seed']} seed {s['angle_seed']}. Valid release {v['plausible_start']}, early {v['early']}, corrections {v['angle_updates']}, close {v['next_grip']}, outcome {v['sponge_evidence']}.")
                finished+=1
            else:vals=['Pending']+['—']*5
            txt.append('| '+' | '.join(map(str,[s['seed'],s['angle_seed'],*vals]))+' |')
        atomic(O/'GalBot-wrist-angle.md','\n'.join(txt)+'\n')
        if finished==4:return
        if not any(j[0].split('_')[0]==job for j in queue()):
            alert('a11-missing','Check incomplete sponge alignment tests.');return
        time.sleep(16)
if __name__=='__main__':
    lock=open(F/'a11.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

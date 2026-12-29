"""Resume the one trial interrupted before its assigned choice.

The original failed attempt, plan, learner and evaluation sets stay read-only.
Only row 23 is eligible, with a new trial directory and real new Slurm ID.
"""
import json,datetime,fcntl,os,sys,time
from pathlib import Path
from feedback_contact_learn import (CODE,R,H,digest,read,atomic,stamp,trial,collect as raw,summary,fit,FEATURES,O)

ORIGINAL=H/'rl-wall-a'
RESUME=H/'rl-first-retry-b'
PIN='aba70f2e11765d81d299d6736b5ffb91c364e9cdb470171b1c7c5a6679c31330'
ERROR='fe8a429d05edbad5c2c726bbea686411fdd1aacf39315cda40085cb1bca0d7fc'
INDEX=23

def check_interruption():
    assert __debug__ and digest(R/'registered.json')==CODE and digest(ORIGINAL/'sources.json')==PIN
    assert (ORIGINAL/'job.id').read_text().strip()=='102005'
    log=ORIGINAL/'logs/learn-102005-23.log'
    failed=ORIGINAL/'102005'/'23'
    assert not (failed/'summary.json').exists()
    assert digest(log)==ERROR and 'StatusCode.DEADLINE_EXCEEDED' in log.read_text()
    assert read(failed/'run/progress.json')['tick']==1200
    f,=failed.glob('run/episodes/*/env_0000/episode_000000/events.jsonl')
    hits=[json.loads(line)['point'] for line in f.read_text().splitlines() if '"type": "score_point"' in line]
    assert hits==['1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm','3_part_in_box_stable']
    p=read(ORIGINAL/'plan.json')
    assert len(p)==24 and p[INDEX]['scene']==620 and p[INDEX]['learn_pair']==11
    assert p[INDEX]['learn_draw']==0 and p[INDEX]==dict(p[22],learn_draw=0)
    assert digest(ORIGINAL/'plan.json')==read(ORIGINAL/'sources.json')[str(ORIGINAL/'plan.json')]
    return p[INDEX]

def retry_meta():
    assert all((RESUME/name).resolve(strict=True)==(ORIGINAL/name).resolve(strict=True)
               for name in ('plan.json','sources.json','source'))
    job=(RESUME/'job.id').read_text().strip()
    rec=read(RESUME/'attempt.json')
    assert job.isdigit() and rec['job']==job and rec['row']==INDEX and rec['failure_log']==ERROR
    return job

def submit():
    from hybrid_budget import queue,available
    from hybrid_launch import D,alive,shell,LIMIT
    from htx_jobs import record
    from feedback_residual_report import training,group,review
    check_interruption()
    with (D/'match-submit.lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if (RESUME/'job.id').exists():
            print('Already submitted',retry_meta());return
        assert alive() and time.time()+3100<LIMIT and not any((d/'STOP').exists() for d in (ORIGINAL,RESUME,R))
        jobs=queue()
        if available(jobs)<1:
            print('No free slot');return
        if any(j[0].split('_')[0] in ('102005','102113')and 'JobHeldUser' not in j[4] for j in jobs):
            print('RL slot in use');return
        rows=group(training())
        assert review(rows)['result']=='evidence to continue sampling'
        net=sum(b['reward']-a['reward']for a,b in rows if a['status']==b['status']=='decision')
        if net<=0:
            print('No observed benefit. Keep held.');return
        (RESUME/'logs').mkdir(parents=True,exist_ok=True)
        for name in ['plan.json','source','sources.json']:
            f=RESUME/name
            if not f.exists():f.symlink_to((ORIGINAL/name).resolve(strict=True),target_is_directory=name=='source')
            assert f.resolve(strict=True)==(ORIGINAL/name).resolve(strict=True)
        assert available(queue())>=1
        script_sha=digest(Path('pilot/hybrid.sh'))
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
                  '--time=50','--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
                  '--array=11-11%1','--export=ALL,GALBOT_LEARN_ROW=23','-J','htx',
                  '-o',str(RESUME/'logs/%A-%a.log'),'pilot/hybrid.sh',RESUME.name,PIN).split(';')[0].strip()
        assert job.isdigit()
        atomic(RESUME/'job.id',job)
        rec=dict(job=job,row=INDEX,prior='102005_11',original_tick=1200,failure_log=ERROR,
                 source_digest=PIN,registration=CODE,script_sha=script_sha)
        atomic(RESUME/'attempt.json',json.dumps(rec,indent=2))
        assert retry_meta()==job
        record(job,'ecm-hyb-rl-first-retry')
        print('Retry submitted',job,'remaining',available(queue()))
        with Path('log.md').open('a')as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Recover one missing randomized observation\n\nJob {job} reruns control row 23 at start 620. Job 102005 task 11 lost the connection at tick 1200, before sponge pickup or the assigned choice. All original results are preserved. Same snapshot and random assignment. Record the new job ID in the ledger. The previously completed trial 22 remains unchanged.\n')

def collect(tag,records):
    rows=raw(tag,records)
    if tag!='rl-wall-a' or not (RESUME/'job.id').is_file():return rows
    cfg=check_interruption()
    job=retry_meta()
    assert rows[INDEX]==dict(status='started')
    replacement=trial(RESUME,job,INDEX,cfg)
    if 'pair' in replacement:
        replacement['rerun_of']='102005_23'
        replacement['source_pin']=PIN
    rows[INDEX]=replacement
    return rows

def folder_for(tag,job,index,row):
    if 'rerun_of' in row:
        assert tag=='rl-wall-a'and index==INDEX and row['key']==retry_meta()+'_'+str(INDEX)
        return RESUME/retry_meta()/str(INDEX)
    return H/tag/job/str(index)

def report():
    from feedback_contact_learn import publish
    spec=read(R/'registered.json')
    assert digest(R/'registered.json')==CODE
    rows=collect('rl-wall-a',spec['training'][:24])+collect('rl-wall-b',spec['training'][24:])
    if 'rerun_of' not in rows[INDEX]:
        publish()
        return
    active,totals=summary(rows)
    arrived=sum('pair'in x for x in rows)
    both=sum(all('pair'in x for x in rows[i:i+2])for i in range(0,len(rows),2))
    out=dict(weights=fit(active).tolist(),features=FEATURES,records=rows,trial_only=True,
             complete_pairs=both,chosen_updates=len(active),register=CODE,repeat=read(RESUME/'attempt.json'))
    lead=f'{arrived}/48 episodes, {both}/24 pairs, {len(active)} eligible decisions from complete pairs.'
    msg=['# Last-wall reinforcement learning','',stamp(),'',lead,'',
       'Training only. The reward is a new wall point followed by a normal withdrawal with retained grip. The frozen policy has a separate test. Earlier trajectories can differ.',
       '',f'Original 102005 row 23 timed out at tick 1200 before it reached the choice. Job {retry_meta()} supplies that one registered control observation. The original attempt is preserved.',
       '','| Action | Decisions | Wall credited | Credited and clear | Mean shift |','|---|---:|---:|---:|---:|']
    for a,n,h,k,m in totals:
        label='Allow up to 16 mm' if a else 'No shift'
        msg.append(f'| {label} | {n} | {h} | {k} | {m:.2f} mm |')
    msg+=['','[Records](GalBot-contact-learning.json) · [Paired comparisons](GalBot-rl-pairs.md)','']
    for f in (R/'running-estimate.json',O/'GalBot-contact-learning.json'):atomic(f,json.dumps(out,indent=1))
    atomic(O/'GalBot-contact-learning.md','\n'.join(msg))
    print(lead,totals)
if __name__=='__main__':
    if sys.argv[1:]==['submit']:submit()
    else:report()

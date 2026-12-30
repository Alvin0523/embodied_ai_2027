"""Retry only the pairs blocked before simulator entry by the initial C53 configuration check."""
from recheck_intent_reset import *
def retry():
    assert ids(stage)==['89769'] and protocol()==read(S/(stage+'.json'))
    affected=list(range(5))
    for i in affected:
        for k in (i,i+8):
            log=next((D/'logs').glob(f'{stage}-{k}-*.log')).read_text()
            assert 'line 47, in main' in log and log.strip().endswith('AssertionError')
            assert not list((S/stage).glob(f'{k}-*'))
    while alive():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=queue()
            cap=min(4,lanes(jobs))
            if cap>0 and not any(j[0] in [f'89769_{k}' for k in affected] for j in jobs):
                assert alive() and ids(stage)==['89769']
                assert not any(k%8 in affected for k in done(stage))
                job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=25','--gres=gpu:1',f'--array=0-4%{cap}','-J','ct-check-'+stage,'-o',str(S/(stage+'-%A-%a.log')),'pilot/mv-matched.sh',stage).split(';')[0]
                assert job.isdigit()
                atomic(S/(stage+'.retry.id'),job)
                note('c53-retry',f'Job {job} retries only pairs 0–4. All ten processes failed at the experiment name check before creating a simulator folder. Same starts, timing, thresholds and model settings. Keep the three remaining pairs on the original job.')
                print(stamp(),job,cap,flush=True)
                break
        time.sleep(8)
    if len(ids(stage))<2:return
    while alive():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            jobs=queue()
            waiting=[j for j in jobs if j[0].startswith(job+'_') and j[2]=='PENDING']
            if not waiting:return
            from shared_slots import throttle
            cap=throttle(job,waiting[0][0])
            if cap is None or cap>=4:return
            m=min(4,cap+lanes(jobs))
            if m>cap:
                shell('scontrol','update','JobId='+job,'ArrayTaskThrottle='+str(m))
                print(stamp(),'Reassigned capacity',m,flush=True)
        time.sleep(12)
if __name__=='__main__':
    lock=open(D/'intent-retry.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    retry()

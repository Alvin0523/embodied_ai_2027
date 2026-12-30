"""Start up to four early simulator checks on existing GPUs. Missing cases are retried by the array."""
from mv_schedule import *
import subprocess
from concurrent.futures import ThreadPoolExecutor
def launch(k):
    runs=read(D/'conditions.json')
    ix=[0,1,3,2][k]
    previous='88013_'+str(4+k)
    model_id={'wrist':-1,'direct':1,'paired':3}[runs[ix]['mode']]
    for _ in range(50):
        if model_id<0 or (D/'models'/f'{model_id}.json').exists():break
        time.sleep(1)
    else:return
    jobs={v[0]:v for v in queue()}
    if not pending() or previous not in jobs or jobs[previous][1:3]!=('ct-check-guardedC28','RUNNING'):return
    if list((D/'replay').glob(f'{ix:02}-*/summary.json')):return
    line=shell('scontrol','show','job','-o',previous)
    ident=line.split('JobId=')[1].split()[0]
    assert ident.isdigit() and 'JobName=ct-check-guardedC28 ' in line and 'JobState=RUNNING ' in line
    print(stamp(),'replay',ix,'in allocated job',ident,flush=True)
    with open(D/'logs'/f'early-{ix}.log','a') as log:
        r=subprocess.run(['srun','--jobid='+ident,'--overlap','-n1','-c4','--gres=gpu:1',
            '--time=00:09:00','bash','pilot/mv-early.sh',str(ix)],stdout=log,stderr=subprocess.STDOUT)
    print(stamp(),'replay',ix,'exit',r.returncode,flush=True)
if __name__=='__main__':
    assert all(x['ready'] and x['settled'] for x in read(D/'preflight.json'))
    with ThreadPoolExecutor(4) as pool:list(pool.map(launch,range(4)))

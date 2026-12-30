"""Backfill the last four assigned GalBot GPUs with the four matched fits."""
from mv_schedule import *
from concurrent.futures import ThreadPoolExecutor
import subprocess
def launch(k):
    array=Path('out/approach-study/confirm/guardedC28.id').read_text().strip()
    item=array+'_'+str(4+k)
    while pending():
        jobs={r[0]:r for r in queue()}
        if item not in jobs:return
        j=jobs[item]
        if j[2]=='RUNNING' and j[1]=='ct-check-guardedC28' and j[-1]==1:break
        if j[2]!='PENDING':return
        time.sleep(5)
    else:return
    line=shell('scontrol','show','job','-o',item)
    ident=line.split('JobId=')[1].split()[0]
    assert ident.isdigit() and 'JobName=ct-check-guardedC28 ' in line and 'JobState=RUNNING ' in line
    print(stamp(),'fit',k,'in allocated job',ident,flush=True)
    with open(D/'logs'/f'overlap-{k}.log','a') as log:
        result=subprocess.run(['srun','--jobid='+ident,'--overlap','-n1','-c3','--gres=gpu:1',
            '--time=00:09:00','bash','pilot/mv-overlap.sh',str(k)],stdout=log,stderr=subprocess.STDOUT)
    print(stamp(),'fit',k,'exit',result.returncode,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(launch,range(4)))

from mv_schedule import D,pending,shell,queue,stamp,fcntl
from confirm_watch import ids
from concurrent.futures import ThreadPoolExecutor
from mv_report import note
from pathlib import Path
import subprocess
def train(k):
    if (Path('out/landing/models')/f'land-motion-{k}.json').exists():return
    item=ids('guardedC31')[0]+'_'+str(k)
    j=jobs[item]
    assert j[2]=='RUNNING' and j[1]=='ct-check-guardedC31' and j[-1]==1
    line=shell('scontrol','show','job','-o',item)
    ident=line.split('JobId=')[1].split()[0]
    assert ident.isdigit() and 'JobName=ct-check-guardedC31 ' in line and 'JobState=RUNNING ' in line
    print(stamp(),k,ident,flush=True)
    with open(D/'logs'/f'motion-fit-{k}.log','a') as log:
        result=subprocess.run(['srun','--jobid='+ident,'--overlap','-n1','-c2','--gres=gpu:1','--time=00:09:00','bash','pilot/open-motion-overlap.sh',str(k)],stdout=log,stderr=subprocess.STDOUT)
    print(stamp(),'fit',k,'exit',result.returncode,flush=True)
if __name__=='__main__':
    lock=open(D/'motion-fit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert pending()
    jobs={r[0]:r for r in queue()}
    note('motion-fit','Run eight fits inside the existing C31 allocations. Each arm of the comparison trains two seeds on the same 802 episodes with 49 disjoint development episodes. Motion history includes wrist displacement and prior handle features from 12 frames earlier. Compare previous-command error on or off and extra loss weight around contact on or off. Confirmed the live buffer matches the cached training features. No simulator score or future observations enter control.')
    with ThreadPoolExecutor(8) as pool:list(pool.map(train,range(8)))

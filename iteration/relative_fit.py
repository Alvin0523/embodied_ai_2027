"""Reuse only two of our running paired allocations. Never request an extra GPU."""
from mv_frontier import *
from concurrent.futures import ThreadPoolExecutor
def worker(k):
    for trial in range(6):
        if (Path('out/landing/models')/f'land-motion-{k}.json').is_file():return
        if not pending():return
        jobs=queue()
        eligible=[]
        for j in jobs:
            if j[1] not in ('ct-check-guardedC49','wipe-live-w3','wipe-live-w5') or j[2]!='RUNNING' or j[-1]!=1:continue
            if int(j[0].split('_')[-1])%2!=k%2:continue
            age=list(map(int,j[3].split(':')))
            if len(age)!=2 or age[0]>2:continue
            eligible.append((age,j))
        if not eligible:
            time.sleep(40);continue
        _,j=min(eligible)
        line=shell('scontrol','show','job','-o',j[0])
        ident=line.split('JobId=')[1].split()[0]
        assert ident.isdigit() and 'JobName='+j[1]+' ' in line and 'JobState=RUNNING ' in line
        print(stamp(),k,j[0],ident,flush=True)
        with open(D/'logs'/f'motion-fit-{k}.log','a') as log:
            result=subprocess.run(['srun','--jobid='+ident,'--overlap','-n1','-c2','--gres=gpu:1','--time=00:08:00','bash','pilot/open-motion-overlap.sh',str(k)],stdout=log,stderr=subprocess.STDOUT)
        print(stamp(),k,result.returncode,flush=True)
        if result.returncode==0:return
        time.sleep(34)
if __name__=='__main__':
    lock=open(D/'relative-fit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    note('motion-relative','Promote the winning two-seed screen to full 20-output controllers for validation only. Relative wrist XYZ and 12-tick motion and landmark history. Keep the heading, grip commands, rotation representation and camera interlocks. Compare 8 and 9 against absolute 0 and 1 on seeds 1181 and 1182. Jobs share two existing GalBot Slurm allocations and check available GPU memory before fitting.')
    with ThreadPoolExecutor(2) as ex:list(ex.map(worker,[8,9]))

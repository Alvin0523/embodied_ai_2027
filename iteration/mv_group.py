"""One Slurm GPU per matched scene, three isolated gRPC/Isaac processes."""
from mv_schedule import pending,D,read,Path,os,time,shell
import subprocess
def complete(k):
    for file in (D/'replay').glob(f'{k:02}-*/summary.json'):
        a=read(file)
        if a['trial']==k and a['assisted'] and a['steps']==a['cut']+1080:return True
    return False
def group():
    k=int(os.environ['SLURM_ARRAY_TASK_ID'])
    batch=[i for i in range(k*3,k*3+3) if not complete(i)]
    if not batch or not pending():
        print('Already tested or paused',k);return
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert ',' not in gpu
    free=int(shell('nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'))
    concurrent=max(1,min(2,free//29000))
    print('free MiB',free,'parallel',concurrent,'cases',batch,flush=True)
    active=[];failed=[]
    while active or batch:
        for i,child,log in list(active):
            if child.poll() is None:continue
            log.close();active.remove((i,child,log))
            if child.returncode or not complete(i):failed.append(i)
            print('completed',i,child.returncode,flush=True)
        if batch and len(active)<concurrent and pending():
            i=batch.pop(0)
            env=dict(os.environ,SLURM_ARRAY_TASK_ID=str(i))
            log=open(D/'logs'/f"trial-{i}-{os.environ['SLURM_JOB_ID']}.log",'a')
            child=subprocess.Popen(['bash','pilot/mv-replay.sh'],env=env,stdout=log,stderr=subprocess.STDOUT)
            active.append((i,child,log));time.sleep(8)
        else:
            if not pending():batch.clear()
            time.sleep(2)
    if failed:raise RuntimeError(f'Incomplete {failed}')
if __name__=='__main__':group()

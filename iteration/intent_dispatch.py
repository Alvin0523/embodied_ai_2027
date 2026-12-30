"""Run an independent intent experiment without overlap with held slots."""
import datetime,fcntl,json,sys,time
from pathlib import Path
from packing_slots import D,ROOT,capacity,queue,alive,shell,atomic,stamp,note,read
from confirm_watch import deadline
def dispatch(kind,count,limit,purpose):
    root=Path('out/recheck')/('intent-'+kind)
    logs=root/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    receipt=root/'job.id'
    script='pilot/intent-'+kind+'.sh'
    assert __debug__ and Path(script).is_file() and count>=limit>0
    name='ecm-intent-'+kind
    while alive() and time.time()+27*60<deadline:
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if receipt.is_file():return receipt.read_text().strip()
            if any((p/'STOP').exists() for p in [root,ROOT,root.parent]):return
            jobs=queue()
            slots=min(capacity(jobs),limit)
            if slots and not any(j[1]==name for j in jobs):
                if {(j[0],j[2]) for j in jobs}!={(j[0],j[2]) for j in queue()}:continue
                bound=datetime.datetime.fromtimestamp(deadline-60).strftime('%Y-%m-%dT%H:%M:%S')
                job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1',
                     '--no-requeue','--time=25','--deadline='+bound,f'--array=0-{count-1}%{slots}',
                     '-J',name,'-o',str(logs/'%A-%a.log'),script).split(';')[0]
                assert job.isdigit()
                atomic(receipt,job)
                print(stamp(),kind,job,slots,purpose,flush=True)
                note('intent-'+kind+'-'+job,f'Job {job} on up to {slots} GPUs. {purpose} [Run logs]({logs.resolve()}).')
                return job
            print(stamp(),kind,'waiting for capacity',flush=True)
        time.sleep(12)
if __name__=='__main__':print(dispatch(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]))

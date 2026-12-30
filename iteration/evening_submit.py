import json,fcntl,sys,datetime,time
from evening_budget import BASE,deadline,alive,D
from packing_slots import shell,atomic,read,note,queue,stamp
from evening_capacity import capacity
def submit(name,plan,cap=8,script='pilot/evening.sh',minutes=25):
    base=BASE/name
    logs=base/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    receipt=base/'job.id'
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():return receipt.read_text().strip()
        if not alive() or (base/'STOP').exists() or time.time()+(minutes+2)*60>deadline:return
        jobs=queue()
        slots=min(cap,len(plan),capacity(jobs))
        label='ecm-eve-'+name
        if not slots or any(j[1]==label for j in jobs):return
        atomic(base/'plan.json',json.dumps(plan,indent=2))
        if capacity(queue())<slots:return
        bound=datetime.datetime.fromtimestamp(deadline-60).strftime('%Y-%m-%dT%H:%M:%S')
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
            '--time='+str(minutes),'--deadline='+bound,f'--array=0-{len(plan)-1}%{slots}',
            '-J',label,'-o',str(logs/'%A-%a.log'),script,name).split(';')[0]
        assert job.isdigit()
        atomic(receipt,job)
        print(stamp(),job,name,slots,flush=True)
        note('evening-'+job,f"Follow-up job {job}, {name}, up to {slots} GPUs. [Plan]({(base/'plan.json').resolve()}).")
        return job
def first():
    ref=read(BASE.parent/'phase-full/plan.json')['reference']
    return [dict(reference=ref,mode=m,scene=s,steps=3000,adjust=a) for m in ('event','fixed') for s in (1217,6361,3190,5962) for a in (False,True)]
if __name__=='__main__':print(submit('pickup',first()))

"""Submit under the existing shared eight-GPU budget and project deadline."""
from wipe_next import D,alive,queue,shell,note,fcntl,atomic,O,stamp,read,time,alert
from shared_slots import available
from packing_replay import ROOT
import json
def capacity(jobs):
    # Slurm afterok with all predecessor indices is mutually exclusive. No changes to other jobs.
    jobs=[j for j in jobs if 'JobHeldUser' not in j[4]]
    a='90382';b='90402'
    child=[j for j in jobs if j[0].startswith(b+'_')]
    if child and all(j[2]=='PENDING' and 'Dependency' in j[4] for j in child) and any(j[0].startswith(a+'_') for j in jobs):
        data=[s for s in shell('scontrol','show','job','-o',b).splitlines() if 'JobState=PENDING' in s]
        if data and all('afterok:'+a+'_*(unfulfilled)' in s.split('Dependency=')[1].split()[0].split(',') and '?' not in s.split('Dependency=')[1].split()[0] for s in data):
            return min(available([j for j in jobs if not j[0].startswith(k+'_')]) for k in [a,b])
    # A one-GPU job depending on multiple specific running tasks cannot
    # overlap any of them. Bound both sides of its dependency, using all
    # other jobs as reservations. Only rely on plain AND dependencies.
    for j in jobs:
        if j[2]!='PENDING' or 'Dependency' not in j[4] or '_' in j[0] or j[-1]!=1:continue
        row=shell('scontrol','show','job','-o',j[0])
        dep=next((s[11:] for s in row.split() if s.startswith('Dependency=')),'')
        if '?' in dep:continue
        running={q[0] for q in jobs if q[2]=='RUNNING'}
        import re
        ids=set(re.findall(r'(?:^|,)afterany:([0-9]+_[0-9]+)\(unfulfilled\)(?=,|$)',dep))&running
        if ids:
            return min(available([q for q in jobs if q[0]!=j[0]]),available([q for q in jobs if q[0] not in ids]))
    return available(jobs)
def submit(label,plan,script='pilot/packing-replay.sh',limit=3,minimum=1):
    folder=ROOT/label;folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'job.id'
    with open(D/'match-submit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            assert read(folder/'plan.json')==plan
            return receipt.read_text().strip()
        if not alive():return
        jobs=queue()
        cap=min(capacity(jobs),limit,len(plan))
        print(stamp(),label,'available',cap,flush=True)
        if cap<minimum or not alive():return
        if any(j[1]=='pack-'+label for j in jobs):return
        atomic(folder/'plan.json',json.dumps(plan,indent=2))
        if set(j[0] for j in jobs)!=set(j[0] for j in queue()):return
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1',f'--array=0-{len(plan)-1}%{cap}','-J','pack-'+label,'-o',str(folder/'trial-%A-%a.log'),script,label).split(';')[0]
        assert job.isdigit()
        atomic(receipt,job)
        note('packing-'+label,f'Job {job} with up to {cap} GPUs in {label}. {len(plan)} tests. [Plan]({folder.resolve()}/plan.json) · [Results]({O}/GalBot-packing-loop.md).')
        print(stamp(),label,'submitted',job,flush=True)
        return job
FIRST=[dict(key=k,mode='audit') for k in ['C53-4','C55-7','C54-10','C54-6']]
if __name__=='__main__':
    while alive() and not submit('A15',FIRST,minimum=1):time.sleep(12)

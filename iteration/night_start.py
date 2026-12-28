"""Submit one explicit, reviewed Slurm experiment. No polling or changes to other jobs."""
import fcntl, os, re, datetime, time, json, sys, hashlib, pathlib
from evening_budget import BASE,D,ROOT,S
from evening_capacity import capacity,queue
from confirm_watch import atomic,read,shell,stamp
Path=pathlib.Path
LIMIT=datetime.datetime(2026,12,29,11,45,tzinfo=datetime.timezone.utc).timestamp()
def allowed(folder):
    dirs=[BASE,BASE.parent,ROOT,D,S,S.parent,folder,*map(Path,['out/finish','out/carry','out/wipe','out/joint-pilot','out/joint-drive','out/transfer'])]
    return time.time()<LIMIT and not any((p/'STOP').exists() for p in dirs)
def paths(name,script):
    if not re.fullmatch('night-[a-z0-9-]+',name) or not re.fullmatch('night_[a-z0-9_]+',script):
        raise ValueError('invalid experiment name or script')
    return BASE.parent/name,Path('iteration',script+'.py')
def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dispatch(name,script,cap,minutes,reason):
    root,entry=paths(name,script)
    assert __debug__ and entry.exists() and 0<cap<=8 and 1<=minutes<=180 and reason.strip()
    plan=root/'plan.json'
    rows=read(plan)
    assert isinstance(rows,list) and 1<=len(rows)<=64 and all(isinstance(r,dict) for r in rows)
    logs=root/'logs'
    logs.mkdir(exist_ok=True)
    receipt=root/'job.id'
    label='ecm-'+name
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            print('Previously launched',receipt.read_text())
            return
        deadline=min(LIMIT, time.time()+60*(minutes*len(rows)+20))
        assert allowed(root) and time.time()+60*(minutes+2)<deadline
        jobs=queue()
        slots=min(cap,len(rows),capacity(jobs))
        assert slots>0 and all(j[1]!=label for j in jobs)
        snap=dict(script=script,stamp=stamp(),slots=slots,minutes=minutes,description=reason,
             size=len(rows),entry_hash=checksum(entry),plan_hash=checksum(plan))
        atomic(root/'dispatch.json',json.dumps(snap,indent=2))
        bound=datetime.datetime.fromtimestamp(deadline).strftime('%Y-%m-%dT%H:%M:%S')
        assert capacity(queue())>=slots and allowed(root)
        jid=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
            '--time='+str(minutes),'--deadline='+bound,f'--array=0-{len(rows)-1}%{slots}',
            '-J',label,'-o',str(logs/'%A-%a.log'),'pilot/night.sh',name,script).split(';')[0]
        assert jid.isdigit()
        atomic(receipt,jid)
        with Path('log.md').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.write(f'\n### {stamp()} · {name}\n\nJob {jid}, {len(rows)} trials on up to {slots} GPUs. {reason} [Plan]({plan.resolve()})\n')
        print(stamp(),name,jid,slots)
def verify(name,script):
    root,entry=paths(name,script)
    spec=read(root/'dispatch.json')
    assert __debug__ and allowed(root) and spec['entry_hash']==checksum(entry)
    assert spec['script']==script and spec['plan_hash']==checksum(root/'plan.json')
    assert (root/'job.id').read_text().strip()==os.environ['SLURM_ARRAY_JOB_ID']
    assert 0<=int(os.environ['SLURM_ARRAY_TASK_ID'])<spec['size']
if __name__=='__main__':
    if sys.argv[1]=='--verify':verify(*sys.argv[2:])
    else:dispatch(*sys.argv[1:3],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])


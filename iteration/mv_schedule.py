"""Enqueue one stage behind its predecessor and share the eight-slot account budget."""
from shared_slots import available
from confirm_watch import queue,shell,stamp,alert,atomic,read,stopped,deadline,Path,os,fcntl,time,traceback
D=Path('out/finish/multiview')
def pending():
    return (not stopped() and time.time()+26*60<deadline and
        not any((p/'STOP').exists() for p in (D,D.parent,Path('out/carry'))))
def submit(label,jobname,script,n,prior,afterok,mem,cpu):
    lock=open(D/'submit.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    dst=D/(label+'.id')
    if dst.exists():return dst.read_text().strip()
    assert pending() and prior.isdigit()
    jobs=queue()
    rest=[v for v in jobs if v[0].split('_')[0]!=prior]
    assert not any(v[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for v in rest),rest
    slots=min(available(rest),n)
    assert slots>0
    dep=('afterok:' if afterok else 'afterany:')+prior
    args=['sbatch','--parsable','-p','raus','-c',str(cpu),'--mem='+mem,'--time=25','--gres=gpu:1',
          f'--array=0-{n-1}%{slots}','-J',jobname,'--dependency='+dep,'--kill-on-invalid-dep=yes',
          '-o',str(D/'logs'/(label+'-%A-%a.log')),'pilot/'+script+'.sh']
    job=shell(*args).split(';')[0]
    assert job.isdigit()
    atomic(dst,job)
    print(stamp(),label,job,dep,'GPU cap',slots,flush=True)
    return job
def start():
    assert (D/'data.pt').exists()
    for key in ['prepare','pack','preflight']:
        job=(D/(key+'.id')).read_text().strip()
        states=shell('sacct','-n','-X','-j',job,'-o','State','-P').splitlines()
        assert states and all(s.strip()=='COMPLETED' for s in states),(key,states)
    job=submit('fit','aim-train-mv','mv-fit',4,Path('out/approach-study/confirm/guardedC28.id').read_text().strip(),False,'40G',6)
    while pending() and any(j[0].split('_')[0]==job for j in queue()):time.sleep(20)
    if not pending():return
    for i in range(4):
        m=read(D/'models'/f'{i}.json')
        assert m['paired']==bool(i//2) and m['draw']==read(D/'models'/f'{i%2}.json')['draw']
    print(stamp(),'All four matched fits present.',flush=True)
if __name__=='__main__':
    try:start()
    except Exception:
        traceback.print_exc()
        alert('mv-fit','Check out/finish/multiview/logs/schedule.log')
        raise


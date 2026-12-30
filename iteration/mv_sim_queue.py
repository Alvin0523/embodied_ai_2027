"""Launch all missing cases exactly once behind training. Monitor the full set."""
from mv_schedule import *
from mv_group import complete
def launch():
    prior=(D/'fit.id').read_text().strip()
    first=Path('out/approach-study/confirm/guardedC28.id').read_text().strip()
    assert all(x['settled'] and x['ready'] for x in read(D/'preflight.json'))
    assert len(read(D/'conditions.json'))==21
    assert all((D/'models'/f'{i}.pt').is_file() for i in range(4))
    lock=open(D/'submit.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    dst=D/'replay.id'
    if dst.exists():return dst.read_text().strip()
    jobs=queue()
    assert pending() and prior.isdigit() and first.isdigit()
    rest=[j for j in jobs if j[0].split('_')[0] not in [first,prior]]
    assert not any(v[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for v in rest)
    cap=min(7,available(rest))
    assert cap>0
    # Both arrays must have exited before any new GPU is allocated.
    dep=f'afterany:{first},afterok:{prior}'
    job=shell('sbatch','--parsable','-p','raus','-c','12','--mem=96G','--time=25','--gres=gpu:1',
              f'--array=0-6%{cap}','-J','tray-mv-replay','--dependency='+dep,'--kill-on-invalid-dep=yes',
              '-o',str(D/'logs'/'group-%A-%a.log'),'pilot/mv-group.sh').split(';')[0]
    assert job.isdigit()
    atomic(dst,job)
    print(stamp(),'replay',job,dep,cap,'concurrent GPUs',flush=True)
    return job
if __name__=='__main__':
    try:
        job=launch()
        while pending() and any(j[0].split('_')[0]==job for j in queue()):time.sleep(20)
        if pending():
            missing=[k for k in range(21) if not complete(k)]
            if missing:alert('mv-replay-check','Inspect GalBot multiview missing trials '+str(missing))
            print(stamp(),'missing',missing,flush=True)
    except Exception:
        traceback.print_exc();alert('mv-sim-queue','Check out/finish/multiview/logs/replay-launch.log');raise

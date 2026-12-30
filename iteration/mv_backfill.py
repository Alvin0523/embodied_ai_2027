"""Start the existing C22 comparison as soon as a C29 worker finishes."""
from partial_launch import specs_for,pending,ids,queue,active,R,S,submit,spec,read,done,audit,time,stamp,fcntl,alert,traceback
from shared_slots import available
from mv_schedule import D
import subprocess
stage='guardedC22'
def run():
    lock=open(D/'backfill.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if ids(stage) or not (R/'FINISHED-C21').exists() or (R/'FINISHED').exists():return
    with open(R/'follow.lock','a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:return
    old=done('guardedC21')
    assert len(old)==8
    for r in old.values():
        assert not r['premature'] and not r.get('premature_sponge')
        audit(r)
    plan=specs_for(22)
    assert not any(v['enable_next'] for v in plan)
    while pending() and not ids(stage):
        jobs=queue()
        if not active(jobs,'guardedC29'):return
        if any(v['premature'] for v in done('guardedC29').values()):return
        if any(j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) and j[1]!='ct-check-guardedC29' for j in jobs):return
        cap=min(4,available(jobs))
        if not cap:time.sleep(5);continue
        spec(stage,plan)
        assert read(S/(stage+'.json'))==plan
        now=queue()
        if not active(now,'guardedC29') or available(now)<cap:return
        if not submit(stage,list(range(8)),cap):return
        job=ids(stage)[0];print(stamp(),job,'starting cap',cap,flush=True)
        break
    else:return
    while pending() and cap<4:
        jobs=queue()
        left=[j for j in jobs if j[0].split('_')[0]!=job]
        if not any(j[0].split('_')[0]==job and j[2]=='PENDING' for j in jobs):return
        if any(v['premature'] for s in ('guardedC29',stage) for v in done(s).values()):return
        new=min(4,available(left))
        if new>cap:
            u=subprocess.run(['scontrol','update','JobId='+job,'ArrayTaskThrottle='+str(new)],timeout=10)
            print(stamp(),job,'requested cap',new,'return code',u.returncode,flush=True)
            if not u.returncode:cap=new
            elif not active(left,'guardedC29'):return
        time.sleep(7)
if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc();alert('backfill-lids','Check multiview/logs/backfill.log')

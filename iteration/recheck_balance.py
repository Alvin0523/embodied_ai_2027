"""Use released slots for W6, then paired full policy trials. Leave the held decoder alone."""
from wipe_next import *
from shared_slots import throttle
def expand(label,job,limit):
    lock=open(D/'match-submit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
    jobs=queue();group=[r for r in jobs if r[0].split('_')[0]==job]
    if not group:return False
    assert all(v[-1]==1 and v[1]==label for v in group)
    standby=[v for v in group if v[2]=='PENDING']
    if not standby:return True
    before=throttle(job,standby[0][0])
    if before and lanes(jobs)>0:
        after=min(len(group),limit,before+lanes(jobs))
        if after>before:
            shell('scontrol','update','JobId='+job,'ArrayTaskThrottle='+str(after))
            note('expanded-'+job+'-'+str(after),f'Use capacity released by finished tasks for {label} job {job}. Increase from {before} to {after} active workers within the eight-slot shared account limit.')
            print(stamp(),job,before,after,flush=True)
    return True
if __name__=='__main__':
    lock=open(W/'balance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while alive():
        try:
            if any(j[1]=='wipe-live-w5' for j in queue()):time.sleep(8);continue
            if expand('wipe-live-w6',(W/'w6.id').read_text().strip(),2):time.sleep(10);continue
            if not expand('ct-check-guardedC50',ids(st(50))[0],4):break
        except Exception:traceback.print_exc()
        time.sleep(17)

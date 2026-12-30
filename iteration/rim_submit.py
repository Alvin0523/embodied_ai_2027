"""Serialize diagnostic arrays behind the running comparison. Keep other reservations intact."""
from finish_progress import *
from shared_slots import available
import sys,re
def schedule(stage,batch):
    assert re.fullmatch('guardedC[0-9]+',stage) and re.fullmatch('a[0-9]+',batch)
    lock=open(F/'diag.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=F/(batch+'.id')
    assert pending() and not dest.exists()
    activeid=ids(stage)[-1]
    assert activeid.isdigit()
    current=queue()
    ours=[j for j in current if j[0].split('_')[0]==activeid]
    remaining=[j for j in current if j not in ours]
    assert ours and all(j[1]=='ct-check-'+stage for j in ours)
    assert not any(j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for j in remaining)
    assert all(not r['premature'] and not r.get('premature_sponge') for r in done(stage).values())
    cap=available(remaining)
    assert 0<cap<=8
    job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=64G','--time=15','--gres=gpu:1',f'--array=0-7%{cap}','-J','tray-'+batch,'--dependency=afterany:'+activeid,'-o',str(F/'logs'/(batch+'-%A-%a.log')),'pilot/finish-diagnostic.sh',batch).split(';')[0]
    assert job.isdigit()
    atomic(dest,job)
    print(stamp(),batch,job,'after',activeid,'max concurrent',cap)
if __name__=='__main__':schedule(*sys.argv[1:])

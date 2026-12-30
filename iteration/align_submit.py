from finish_progress import *
def submit_after(stage,batch):
    lock=open(F/'diag.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=F/(batch+'.id')
    assert pending() and not dest.exists()
    activeid=ids(stage)[-1]
    current=[j for j in queue() if j[4]!='(JobHeldUser)']
    assert current and all(j[0].split('_')[0]==activeid for j in current),current
    assert all(not r['premature'] for r in done(stage).values())
    job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=64G','--time=15','--gres=gpu:1','--array=0-7%8','-J','tray-'+batch,'--dependency=afterany:'+activeid,'-o',str(F/'logs'/(batch+'-%A-%a.log')),'pilot/finish-diagnostic.sh',batch).split(';')[0]
    assert job.isdigit()
    atomic(dest,job)
    print(stamp(),job,'after',activeid)
if __name__=='__main__':submit_after('guardedC14','a3')

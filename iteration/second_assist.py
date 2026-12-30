from finish_progress import *
def main():
    lock=open(F/'diag.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    output=F/'a2.id'
    assert not output.exists()
    while pending():
        if (F/'C13-ready').exists() and capacity()==8:
            job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=64G','--time=15','--gres=gpu:1','--array=0-7%8','-J','tray-assist2','-o',str(F/'logs'/'assist2-%A-%a.log'),'pilot/finish-diagnostic.sh','a2').split(';')[0]
            assert job.isdigit()
            atomic(output,job)
            status('Testing release after assisted pickups. Excluded from autonomous totals.')
            print(stamp(),job,flush=True)
            return
        time.sleep(4)
if __name__=='__main__':main()

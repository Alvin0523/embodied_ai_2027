from carry_submit import *
F=Path('out/finish')
def main():
    lock=open(F/'diag.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stage='a1'
    dest=F/(stage+'.id')
    assert not dest.exists()
    while time.time()+15*60<deadline and not stopped() and not any((d/'STOP').exists() for d in [F,R]):
        if (R/'FINISHED').exists() and len(done('guardedC12'))==8 and capacity()==8:
            if any(r['premature'] for r in done('guardedC12').values()):break
            job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=64G','--time=15','--gres=gpu:1','--array=0-7%8','-J','tray-assisted','-o',str(F/'logs'/'assisted-%A-%a.log'),'pilot/finish-diagnostic.sh',stage).split(';')[0]
            assert job.isdigit()
            atomic(dest,job)
            print(stamp(),job,flush=True)
            return
        time.sleep(4)
if __name__=='__main__':main()

from carry_submit import *
p=R/'fit.id'
while not p.exists() and not stopped() and not (R/'STOP').exists():
    if capacity()==8:
        job=shell('sbatch','--parsable','-p','raus','-c','5','--mem=22G','--time=15','--gres=gpu:1','--array=0-7','-J','carry-fit','-o',str(R/'logs/fit-%A-%a.log'),'pilot/carry-fit.sh').split(';')[0]
        assert job.isdigit()
        atomic(p,job)
        print(stamp(),job)
        break
    time.sleep(4)

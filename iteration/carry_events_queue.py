from carry_submit import *
p=R/'events.id'
while not stopped() and not (R/'STOP').exists() and not p.exists():
    if (R/'FINISHED').exists() or (R/'status').read_text().startswith('Paused'):
        if capacity()==8:
            n=shell('sbatch','--parsable','-p','raus','-c','5','--mem=24G','--time=15','--gres=gpu:1','--array=0-7','-J','carry-events','-o',str(R/'logs/events-%A-%a.log'),'pilot/carry-events.sh').split(';')[0]
            assert n.isdigit()
            atomic(p,n);print(stamp(),'Offline descent training',n)
            break
    time.sleep(6)

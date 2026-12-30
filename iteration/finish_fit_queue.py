from carry_submit import *
F=Path('out/finish')
p=F/'fit.id'
while not stopped() and not (F/'STOP').exists() and not (R/'STOP').exists():
    if not p.exists() and (F/'data.pt').exists() and (S/'guardedC11.retry.id').is_file() and capacity()>=4:
        n=shell('sbatch','--parsable','-p','raus','-c','5','--mem=26G','--time=15','--gres=gpu:1','--array=0-7%'+str(capacity()),'-J','tray-train','-o',str(F/'logs/train-%A-%a.log'),'pilot/finish-fit.sh').split(';')[0]
        assert n.isdigit()
        atomic(p,n);print(stamp(),n)
        break
    if p.exists():break
    time.sleep(4)

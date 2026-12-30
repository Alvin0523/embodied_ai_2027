from carry_submit import *
F=Path('out/finish')
p=F/'aim/fit.id'
while time.time()+16*60<deadline and not stopped() and not any((r/'STOP').exists() for r in [R,F]):
    if p.exists():break
    a=capacity()
    if (F/'aim/data.pt').exists() and a>=4 and (a<8 or (F/'C13-ready').exists()):
        n=shell('sbatch','--parsable','-p','raus','-c','5','--mem=32G','--time=15','--gres=gpu:1','--array=0-7%'+str(a),'-J','aim-train','-o',str(F/'logs/aim-%A-%a.log'),'pilot/aim-fit.sh').split(';')[0]
        assert n.isdigit()
        atomic(p,n);print(stamp(),n,a)
        break
    time.sleep(3)

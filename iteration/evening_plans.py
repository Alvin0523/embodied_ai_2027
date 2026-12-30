from evening_budget import BASE
from evening_submit import submit,first,read
def enqueue(k):
    if k=='pickup':return submit(k,first())
    if k=='grasp':
        return submit(k,[dict(scene=1217,adjust=a,repeat=i) for i in (0,1) for a in (False,True)],cap=1,script='pilot/evening-grasp.sh')
    if k in ('install','wipe'):
        f=BASE/k/'ready.json'
        if f.exists():return submit(k,read(f),cap=1,script=f'pilot/evening-{k}.sh')
if __name__=='__main__':
    import sys
    print(enqueue(sys.argv[1]),flush=True)

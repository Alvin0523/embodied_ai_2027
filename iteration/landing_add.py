from landing_queue import *
def add(name,seeds,modes,length=1200):
    assert len(seeds)==len(modes)<=8 and len(set(zip(seeds,modes)))==len(seeds)
    plan=read(L/'plan.json')
    assert name.startswith('guardedL') and name not in plan and not (S/(name+'.json')).exists()
    ref=read(S/'verify.json')[0]
    spec(name,[dict(**{k:ref[k] for k in ['model','fit','hide']},approach=mode,pickup='retain1',settled=True,limit=length,scene_seed=v) for v,mode in zip(seeds,modes)])
    atomic(L/'plan.json',json.dumps(plan+[name]))
if __name__=='__main__':
    for n,seeds in enumerate([[2447,2539],[2671,2729]],1):
        add('guardedL%02d'%n,seeds*4,['fusion'+str(i) for i in range(4) for j in range(2)])

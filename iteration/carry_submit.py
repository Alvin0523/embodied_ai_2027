from confirm_watch import *
R=Path('out/carry')
def capacity():
    if stopped() or (R/'STOP').exists():return 0
    return max(0,8-sum(j[-1] for j in queue() if j[2] in ('RUNNING','COMPLETING','CONFIGURING') or j[2]=='PENDING' and 'JobHeldUser' not in j[4]))
def rows(pairs,limit=1200):
    ref=read(S/'verify.json')[0]
    return [dict(**{k:ref[k] for k in ('model','fit','hide')},approach=method,pickup='retain1',settled=True,quiet_views=10,limit=limit,scene_seed=seed) for method,seed in pairs]
def launch(stage,params):
    spec(stage,params)
    assert read(S/(stage+'.json'))==params
    return submit(stage,list(range(len(params))),capacity())
if __name__=='__main__':
    launch('guardedC00',rows([('fusion3',2963),('left2',2447),('fusion2',2671),('fusion2',2729)]+[(method,seed) for method in ('fusion0','fusion2') for seed in (3271,3329)]))

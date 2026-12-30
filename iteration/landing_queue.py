"""Run one experiment array at a time under Zellij and account for other Slurm GPU work."""
from confirm_watch import *
import sys
L=Path('out/landing')
def register(name,seeds,mode,length=1200):
    f=S/(name+'.json')
    ref=read(S/'verify.json')[0]
    assert name.startswith('guardedL') and len(set(seeds))==len(seeds) and len(seeds)<=8
    assert not f.exists()
    spec(name,[dict(**{k:ref[k] for k in ['model','fit','hide']},approach=mode,pickup='retain1',settled=True,limit=length,scene_seed=v) for v in seeds])
def tick():
    jobs=queue()
    busy=sum(j[-1] for j in jobs if j[2] in ('RUNNING','CONFIGURING','COMPLETING') or j[2]=='PENDING' and j[1].startswith(('ct-','land-')))
    tasks=read(L/'plan.json')
    dashboard={}
    for name in tasks:
        training=name.startswith('land-')
        if training:
            need=8
            have={i for i in range(8) if (L/'models'/f'{name}-{i}.json').exists()}
        else:
            need=len(read(S/(name+'.json')))
            rows=done(name);have=set(rows)
        entry=dashboard[name]=dict(complete=sorted(have),jobs=ids(name))
        if not training:
            entry['results']=[{k:r[k] for k in ('k','scene_seed','approach','transfer','scores','permit','premature','first_close')} for r in rows.values()]
        if len(have)==need:
            if not training and any(r['premature'] for r in rows.values()):
                alert(name+'-lock','Early access detected. Inspect before proceeding.');return False
            continue
        if active(jobs,name):break
        if len(ids(name))>=2:
            alert(name+'-failed','Missing jobs after retry. Inspect '+name)
            return False
        if busy>=8:break
        ix=sorted(set(range(need))-have)
        if training:
            arr=','.join(map(str,ix))+'%'+str(min(len(ix),8-busy))
            job=shell('sbatch','--parsable','-p','raus','-c','6','--mem=60G','--time=25','--gres=gpu:1','--array='+arr,'-J',name,'-o',str(L/'logs'/(name+'-%A-%a.log')),'pilot/landing-fit.sh',name).split(';')[0]
            atomic(S/(name+('.retry.id' if ids(name) else '.id')),job)
            print(stamp(),name,job,flush=True)
        else:submit(name,ix,8-busy,bool(ids(name)))
        break
    state=dict(time=stamp(),jobs=jobs,batches=dashboard)
    atomic(O/'GalBot-landing.json',json.dumps(state,indent=2))
    print(stamp(),[(k,len(v['complete'])) for k,v in dashboard.items()],len(jobs),flush=True)
    return True
if __name__=='__main__':
    lock=open(L/'queue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (L/'plan.json').exists():
        register('guardedL00',[2447,2539,2671,2729,2837,2963,3019,3167],'direct')
        atomic(L/'plan.json',json.dumps(['guardedL00']))
    err=0
    while not stopped() and not (L/'STOP').exists():
        try:
            if not tick():break
            err=0
        except Exception:
            traceback.print_exc();err+=1
            if err>=3:break
        time.sleep(10)

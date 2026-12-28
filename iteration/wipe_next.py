"""Advance an assisted trial on verified contact while independent placement testing continues."""
from mv_frontier import *
W=Path('out/wipe')
def alive():
    return pending() and not (W/'STOP').exists()
def collect(label):
    return [read(p) for p in sorted((W/'assisted').glob(label+'-*/summary.json'))]
def wait_for(label):
    expected=len(read(W/(label+'.json')))
    job=(W/(label+'.id')).read_text().strip()
    while alive():
        if not any(j[0].split('_')[0]==job for j in queue()):
            rows=collect(label)
            if len(rows)!=expected:
                alert('wipe-'+label,'Some wipe trials did not finish. Check out/wipe/logs before promotion.');return []
            return rows
        time.sleep(12)
    return []
def launch_wipe(key,rows):
    target=W/(key+'.id')
    if target.exists():return
    while alive():
        lock=open(D/'match-submit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            cap=min(lanes(queue()),len(rows),4)
            if cap>0:
                assert alive() and not target.exists()
                atomic(W/(key+'.json'),json.dumps(rows,indent=2))
                job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1',f'--array=0-{len(rows)-1}%{cap}','-J','wipe-live-'+key,'-o',str(W/'logs'/(key+'-%A-%a.log')),'pilot/wipe-trial.sh',key).split(';')[0]
                assert job.isdigit()
                atomic(target,job)
                note('wipe-'+key,f'{key} job {job} with up to {cap} GPUs. Compare learned wipe transfer on the two recorded 6361 grips. Require stable load and score only live contact. [Settings]({W/(key+".json")})')
                print(stamp(),key,job,cap,flush=True);return
        finally:lock.close()
        time.sleep(10)
def report(key,rows):
    for r in rows:
        note('wipe-check-'+key+str(r['trial']),f"{key}-{r['trial']} with {r.get('variant','original')} controller. Valid start {r['valid']}. Lost load at {r['lost']}. Wipe contacts {r['credited']}.")
def run_next():
    controls=read(W/'w1.json')
    base=[dict(controls[i],variant=v) for v in (' + base',' + base and wrist') for i in (0,2)]
    for key in ('w1','w2','w3'):
        current=wait_for(key)
        if not current or not alive():return
        report(key,current)
        valid=[r for r in current if r['valid'] and r['lost'] is None]
        wins=[r for r in valid if r['credited']]
        if any(len(r['credited'])==5 for r in wins):
            alert(key+'-five','All five contacts detected. Verify clip and grip before transitioning to replacement.');return
        if wins:
            top=max(wins,key=lambda v:len(v['credited']))
            adapt={k:top[k] for k in ('model','variant') if k in top}
            batch=[dict(controls[i],**adapt) for i in (0,2)]
            for r in batch:r['ticks']=min(3800,top['ticks']+1000)
            note('wipe-carryforward-'+key,f"{key} produced live contact. Test the leading controller for a longer period using both earlier grasps and measure coverage of the other faces.")
        elif key=='w1':
            batch=base
        else:
            batch=[dict(controls[i],variant=v) for v in (' + earlier transfer',' + earlier base and wrist') for i in (0,2)]
        if key=='w3':
            if not wins:alert('wipe-rethink','Review the three wipe batches and release footage before further controller changes.');return
            launch_wipe('w4',batch)
            result=wait_for('w4')
            if result:report('w4',result)
            return
        launch_wipe('w'+str(int(key[-1])+1),batch)
if __name__=='__main__':
    lock=open(W/'next.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while alive():
        try:run_next();break
        except Exception:traceback.print_exc();time.sleep(45)

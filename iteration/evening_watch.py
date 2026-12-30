"""Autonomous follow-up and local heartbeat. Scheduler is authoritative."""
import time,datetime,json,fcntl,traceback,subprocess
from evening_next import STAGES,advance,records,job
from evening_budget import BASE,deadline,alive,D
from evening_capacity import capacity,queue
from shared_slots import throttle
from confirm_watch import read,atomic,O,stamp,shell
from mv_report import note
from phase_tracks import tick
def scale():
    if not alive():return
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=queue()
        spare=capacity(jobs)
        if spare<=0:return
        for name in ['pickup','compare','generalize','repeat','extended','wipe','install','grasp']:
            base=BASE/name
            j=job(base)
            if not j or (base/'STOP').exists():continue
            group=[r for r in jobs if r[0].startswith(j+'_') and r[1]=='ecm-eve-'+name]
            pending=[r for r in group if r[2]=='PENDING' and 'Held' not in r[4]]
            if not pending or any(r[-1]!=1 for r in group):continue
            cap=throttle(j,pending[0][0])
            if not cap:continue
            new=min(len(group),cap+spare,3 if name in ['wipe','install','grasp'] else 6)
            if new<=cap:continue
            check=queue()
            if {(r[0],r[2]) for r in jobs}!={(r[0],r[2]) for r in check} or capacity(check)<new-cap:return
            # Slurm can report a partial update when running indices are immutable.
            try:shell('scontrol','update','JobId='+j,'ArrayTaskThrottle='+str(new))
            except subprocess.CalledProcessError:
                if throttle(j,pending[0][0])!=new:raise
            note(f'rollup-{j}-{new}',f'Increased job {j} concurrency to {new} after checking available account capacity.')
            return
def detail(name,r):
    if name=='wipe':
        return f"{r['mode']} · verified handoff {r['valid']}, load lost at {r['lost']}, floor with retention {r['floor_with_retention']}"
    if name=='install':
        return f"Tilt {r['spec']['tilt']} · held {r['valid_prefix']}, release {r['release']}, placed and clear {r['physical_placement']}, final distance {r['physics']['target_end_mm']} mm"
    if name=='grasp':
        return f"Correction enabled {r['adjust']}, valid start {r['valid']}, adjustments {r['adjustments']}, lift {r['verified_lift']}"
    return f"{r['mode']} · {r['score']}/13 · stable {r['stable']} s, permission {r['permission']}, adjustments {r['adjustments']}, verified lift {r['verified_lift']}, release {r['release']}, premature {r['premature']}"
def report():
    jobs=queue()
    active=[j for j in jobs if j[1].startswith('ecm-eve-')]
    count=sum(r[-1] for r in active if r[2]=='RUNNING')
    waiting=sum(r[2]=='PENDING' for r in active)
    table=[];details=[];trials=[];errors=[];progress=[]
    for name in STAGES:
        d=BASE/name;j=job(d)
        if not j:
            table.append(f"| {name} | — | awaits prior results | — | — |")
            continue
        status=[r for r in active if r[0].startswith(j+'_')]
        plan=read(d/'plan.json')
        results=records(name)
        failed=[]
        for i,r in results:
            path=d/j/str(i)/'summary.json'
            desc=detail(name,r)
            kind='assisted' if r['assisted'] else 'from reset'
            details.append(f"| [{j}-{i}]({path.resolve()}) | {kind} | {r['scene']} | {desc} |")
            trials.append(dict(trial=f'{j}-{i}',test=name,description=desc,source=str(path.resolve()),modified=path.stat().st_mtime,assisted=r['assisted'],score=r.get('score')))
            note(f'eve-{j}-{i}',f"Job {j} trial {i}, {name}, scene {r['scene']}, {kind}. {desc}. [Evidence]({path.resolve()}).")
        if not status and len(results)<len(plan):
            failed=sorted(set(range(len(plan)))-{i for i,_ in results})
            errors.append(f'{j} missing completed result files for {failed}')
        for a in status:
            if a[2]=='RUNNING':
                log=d/'logs'/(j+'-'+a[0].split('_')[1]+'.log')
                step=tick(log)
                progress.append(f"{a[0]} at {step:,} ticks" if step else a[0]+' starting')
                if log.exists() and time.time()-log.stat().st_mtime>420:errors.append(f'{a[0]} log has not changed in 7 minutes')
        state=f"{sum(r[2]=='RUNNING' for r in status)} running, {sum(r[2]=='PENDING' for r in status)} queued" if status else ('incomplete' if failed else 'finished')
        table.append(f"| {name} | {j} | {state} | {len(results)}/{len(plan)} | {len(failed) or '—'} |")
    if not active:
        errors.append('No evening job in Slurm. Check the batch table and trial budget.')
    if not alive():errors.append('The evening window has closed or a stop file is present.')
    now=stamp()
    snapshot=dict(time=now,unix=time.time(),running=count,queued=waiting,alerts=errors,workers=progress,trials=trials)
    lines=['# GalBot evening tests', '',f"**{now}** · {count} GalBot GPUs running · {waiting} queued trials · {len(trials)} finished",'',
        'The monitor checks Slurm every 25 seconds. Treat this page as a historical snapshot after two minutes without an update. This batch closes at 23:59 SGT on Dec 28.','',
        ' · '.join(progress) or 'No active workers.', '',*errors,'',
        '| Experiment | Job | Worker status | Results | Missing |','|---|---|---|---|---|',*table,'',
        'The next comparison uses completed, timing-checked pickup results. It also tests the original and motion-history controllers. New starts and repeat starts follow. No change is promoted to a submission automatically.','',
        '## Outcomes','','Only runs from reset count toward autonomous performance. Assisted results start partway through the task. The previous best short preview was 4/13, and the full local episode earned 3/13.','',
        '| Trial | Start | Scene | Measurement |','|---|---|---|---|',*details,'',
        '[Prior comparisons](GalBot-intent.md) · [Placement correction clip](GalBot-correction-C37.mp4) · [Prior assisted sponge slip](GalBot-live-wipe-93296-0.mp4) · [Decision log](../log.md)']
    atomic(O/'GalBot-evening.json',json.dumps(snapshot,indent=2))
    atomic(O/'GalBot-evening.md','\n'.join(lines)+'\n')
    archive=BASE/'hourly';archive.mkdir(exist_ok=True)
    atomic(archive/(time.strftime('%Y%m%d-%H',time.gmtime(time.time()+28800))+'.json'),json.dumps(snapshot,indent=2))
    print(now,count,waiting,len(trials),errors,flush=True)
def main():
    with (BASE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for fn in ([advance,scale,report] if alive() else [report]):
                try:fn()
                except Exception:traceback.print_exc()
            if time.time()>deadline+120 or (BASE/'STOP').exists():return
            time.sleep(25)
if __name__=='__main__':main()

"""Report the isolated full run and matched assisted comparisons without controlling them."""
import datetime, fcntl, json, time, re, traceback
from pathlib import Path
from confirm_watch import read, queue, O, stamp, deadline, atomic
from mv_report import note

R=Path('out/recheck')
F=R/'phase-full'
A=R/'phase-advance'
P=R/'phase-review'
def job(folder):
    path=folder/'job.id'
    return path.read_text().strip() if path.exists() else ''
def status(folder,jobs):
    jid=job(folder)
    if not jid:return 'not submitted'
    group=[q for q in jobs if q[0].split('_')[0]==jid]
    return f'{sum(q[-1] for q in group if q[2]=="RUNNING")} running, {sum(q[2]=="PENDING" for q in group)} queued' if group else 'left Slurm queue'
def tick(path):
    if not path.exists():return 0
    steps=re.findall(r'^run (\d+)\s*$',path.read_text(errors="replace"),re.M)
    return int(steps[-1]) if steps else 0
def overview():
    jobs=queue()
    f=job(F);a=job(A)
    rows=['# Full episode and sponge comparison','',stamp()+' · [Preview history](GalBot-verified.md) · [Log](../log.md)','',
          '## Autonomous fallback from reset','']
    full=F/f/'summary.json'
    trace=F/'logs'/(f+'.log')
    if full.is_file():
        x=read(full)
        details=f"Scene {x['seed']}, {x['steps']} ticks, {x['status']}. Verified end of episode = {x['valid']}. Score recorded {x['score']}/13. [Result]({full.resolve()})"
        rows+=[details]
        note('full-result-'+f,details+' Single local engineering check. Excluded from policy selection.')
    else:
        rows+=[f"Job {f} · {status(F,jobs)} · last progress marker {tick(trace):,}/45,000. Waiting for independent verification of terminal score. [Log]({trace.resolve()})"]
        if status(F,jobs)=='left Slurm queue' and time.time()-trace.stat().st_mtime>90:
            rows+=['**No final result. Check the worker log before counting this run.**']
    rows+=['','## Sponge descent · assisted only','',f'Job {a} · {status(A,jobs)}. Commands through release are replayed. Only post-release control is live. A candidate hold needs a video check.','',
           '| Scene | Method | Box point after release | Approach allowed | Closed | Bounded descent used | Retention candidate |',
           '|---|---|---|---|---|---|---|']
    results={}
    for i in range(8):
        path=A/a/str(i)/'summary.json'
        if a and path.is_file():
            v=read(path);results[i]=v
            cells=[v['scene'],v['sponge_method'],v['plausible_start'],v['permit'] is not None,v['next_grip'] is not None,bool(v['descent']),v['retained_candidate']]
            rows.append('| '+' | '.join(map(str,cells))+' |')
            if v['early']:rows+=['','**Early or unsupported permission. Exclude this attempt.**','']
    pairs=[(results[i],results[i+1]) for i in range(0,8,2) if i in results and i+1 in results]
    valid=[(l,r) for l,r in pairs if l['prefix_sha256']==r['prefix_sha256'] and l['scene']==r['scene']
           and all(x['plausible_start'] and not x['early'] and x['steps']==x['limit'] for x in (l,r))]
    changed=[(l,r) for l,r in valid if r['descent'] and l['permit'] is not None and r['permit'] is not None]
    detail=f"{len(results)}/8 summaries. {len(valid)}/4 valid pairs. {len(changed)} pairs allowed both approaches and activated the new descent. {sum(l['retained_candidate'] for l,r in changed)} baseline and {sum(r['retained_candidate'] for l,r in changed)} new hold candidates on those pairs."
    rows+=['',detail]
    if len(results)==8:note('paired-result-'+a,detail+f' Assisted only. No autonomous credit. [Review]({O}/GalBot-phase-tracks.md).')
    if a and len(results)<8 and status(A,jobs)=='left Slurm queue':rows+=['','Check missing assisted results against the worker logs.']
    rows+=['','## Placement check · offline only','',
           'Of 19 development releases with sponge progression enabled, the live controller recorded two correct and one unsupported permission. With a two-second camera cutoff, a learned check passed three correct and three unsupported starts. It fails the promotion rule. Different observation horizons limit this comparison.',
           '',f'[Diagnostic results]({(P/"seat-probe.json").resolve()}) · [Nine comparisons]({(P/"seat-probe-cases.jpg").resolve()})']
    atomic(O/'GalBot-phase-tracks.md','\n'.join(rows)+'\n')
    print(stamp(),f,status(F,jobs),a,status(A,jobs),len(results),flush=True)
    return full.is_file() and len(results)==8

if __name__=='__main__':
    with (P/'tracks.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<deadline+300:
            try:
                if overview():break
            except Exception:traceback.print_exc()
            time.sleep(30)

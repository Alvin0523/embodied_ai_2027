"""Backfill complete, from-reset pickup comparisons as replay GPUs become free."""
from mv_schedule import *
from confirm_watch import done,ids,spec,S
import subprocess
stage='guardedC29'
def run():
    lock=open(D/'auto.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not ids(stage)
    # Reviewed in the two camera streams. This is a transfer test, not promotion.
    first=[read(next((D/'replay').glob(f'{i:02}-*/summary.json'))) for i in range(3)]
    assert all(x['valid'] and x['seed']==2963 and not x['early'] for x in first)
    assert first[2]['mode']=='paired' and first[2]['hold_candidate']
    assert not any(v['hold_candidate'] for v in first[:2])
    second=read(next((D/'replay').glob('04-*/summary.json')))
    assert second['valid'] and second['mode']=='direct' and second['hold_candidate']
    replay=(D/'replay.id').read_text().strip()
    while pending():
        recent=list(done('guardedC28').values())
        trials=[read(f) for f in (D/'replay').glob('*/summary.json')]
        if any(v['premature'] or v.get('premature_sponge') for v in recent) or any(v['early'] for v in trials):
            alert('mv-transfer-early','Review lid gate before the next multiview transfer test.');return
        jobs=queue()
        # Wait for actual room in the replay tail. All still pending tasks
        # there count against the cap even if temporarily unscheduled.
        if len(recent)==8 and not any(v[1] in ('aim-train-mv','ct-check-guardedC28') for v in jobs):
            other=[j for j in jobs if j[0].split('_')[0]!=replay]
            if any(v[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for v in other):
                time.sleep(10);continue
            slots=min(4,available(other)-sum(j[-1] for j in jobs if j not in other))
            if slots>0:break
        time.sleep(7)
    else:return
    # Alternate the order within each pair to minimize startup bias.
    template=read(S/'guardedC28.json')[0]
    specs=[dict(template,aim=mode,scene_seed=seed,limit=2260,enable_next=False,pickup_correction=False)
           for mode in ('veto','mv-paired','mv-direct') for seed in (2963,2447,6361,6427)]
    assert specs[0]['rim_control'] and specs[0]['extra_lid'] and specs[0]['carry_pair']==2
    assert len(specs)==12 and not any(x.get('enable_next') for x in specs)
    spec(stage,specs);assert read(S/(stage+'.json'))==specs
    (S/stage).mkdir(exist_ok=True)
    jobs=queue()
    assert pending() and not ids(stage)
    assert not any(v[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) and v[0].split('_')[0]!=replay for v in jobs)
    slots=min(slots,available(jobs));assert 0<slots<=4
    job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=25','--gres=gpu:1',
              f'--array=0-5%{slots}','-J','ct-check-'+stage,
              '-o',str(S/(stage+'-%A-%a.log')),'pilot/mv-pair.sh').split(';')[0]
    assert job.isdigit()
    atomic(S/(stage+'.id'),job)
    print(stamp(),stage,'job',job,'concurrent GPUs',slots,flush=True)
    while pending():
        others=queue()
        if not any(v[0].split('_')[0]==job for v in others):break
        remaining=[v for v in others if v[0].split('_')[0]!=job]
        cap=min(4,available(remaining))
        if cap>slots and any(j[0].split('_')[0]==job and j[2]=='PENDING' for j in others):
            result=subprocess.run(['scontrol','update','JobId='+job,'ArrayTaskThrottle='+str(cap)],timeout=15)
            if not result.returncode:
                slots=cap;print(stamp(),'updated concurrency',slots,flush=True)
        time.sleep(10)
    if not pending():return
    rows=done(stage)
    if len(rows)!=12:
        alert('mv-auto-short','Check missing C29 trials in the multiview log.');return
    from carry_report import audit
    for r in rows.values():audit(r)
    if any(r['premature'] for r in rows.values()):alert('mv-auto-early','Review the C29 camera interlock.')
    print(stamp(),'Finished C29, inspect the holds and releases before promotion.',flush=True)
if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc();alert('mv-auto-launch','Check out/finish/multiview/logs/auto.log');raise

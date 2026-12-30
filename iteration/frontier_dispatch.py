"""Schedule isolated late-task tests. Leave previous C-series paused."""
import sys,time,datetime,json,fcntl
from pathlib import Path
from packing_slots import D,ROOT,capacity,queue,alive,shell,atomic,stamp,note,read
from confirm_watch import deadline
def start(kind):
    if kind=='wipe':
        base=Path('out/recheck/frontier-wipe')
        count=4
        args=['pilot/frontier-wipe.sh']
        purpose='Two W12 fits for each of two assisted raised grips from 92912. Verify continuous grip, separation of faces and live credit.'
        cap=4
    elif kind=='pair':
        base=ROOT/'F19'
        plan=[dict(key=r['key'],mode=m) for r in read(ROOT/'A18'/'plan.json') for m in ['fine','settle']]
        count=len(plan)
        args=['pilot/packing-replay.sh','F19']
        purpose='Ten A18 originals compared with settle and 9 mm correction. Paired assisted diagnostics only. Use prior A16/A17 to forecast clearance. Hold original victories and report scene grouping.'
        cap=4
        assert (base/'prediction.json').exists()
    elif kind=='wall':
        base=Path('out/recheck/frontier-wall')
        count=2
        cap=2
        args=['pilot/frontier-wipe-wall.sh','w12-0']
        purpose='Assisted wall diagnostic from retained W12 floor withdrawal on scene 6361. Two lateral bounds. Do not count preceding replayed points.'
    elif kind=='chain':
        base=Path('out/recheck/frontier-chain')
        ref=read(Path('out/recheck/phase-full/plan.json'))['reference']
        settings=dict(ref,approach='motion0')
        plan=[dict(scene=k,steps=4800,bounded=b,reference=settings)
              for k in (5962,1217,6361,3190) for b in (False,True)]
        count=len(plan)
        cap=4
        args=['pilot/frontier-chain.sh']
        purpose='Live handoff from reset with one shared GR00T backbone and W12 floor controller, two descent variants on four previously examined development scenes. No replays or automatic promotion. 4,800 steps each.'
    elif kind=='lift':
        base=Path('out/recheck/frontier-lift')
        count=4
        args=['pilot/frontier-wipe-lift.sh']
        purpose='Two raised grips with W12 fit 0. Require vertical clearance before transit. Compare allowing ordinary planar arm motion with holding wrist XY fixed relative to base. Assisted trials only.'
        cap=4
    elif kind in ('close','replace'):
        base=Path('out/recheck/frontier-'+kind)
        count=4 if kind=='close' else 2
        cap=1
        args=['pilot/frontier-'+kind+'.sh']
        purpose=('Compare a controlled left arm return and disengagement from two already open positions. Measure hinge settling after the trial.'
                 if kind=='close' else 'Test replacement recognition, reach and pickup from two packed, free-hand starts. Measure lift and placement after the trial.')
        purpose+=' Assisted diagnostic only. Official stage prerequisites remain in effect.'
    elif kind=='faces':
        base=Path('out/recheck/frontier-faces')
        count=2
        cap=2
        args=['pilot/frontier-wipe-faces.sh']
        purpose='After the assisted floor withdrawal run all reachable walls in sequence. Compare a direct turn vs extra inward clearance after the first wall. One development scene. No combined score.'
    elif kind=='retry':
        base=Path('out/recheck/frontier-retry')
        count=2
        cap=2
        args=['pilot/frontier-replace-retry.sh']
        purpose='Recheck assisted replacement on the two unchanged recorded starts. Stop the base nearer its target and prevent repeated engagement near the descent boundary. Keep closure conditions identical and verify retained lift separately.'
    else:raise ValueError(kind)
    logs=base/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    receipt=base/'job.id'
    assert Path(args[0]).is_file() and __debug__
    name='ecm-phase-'+kind
    while alive() and time.time()+27*60<deadline:
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if receipt.exists():return receipt.read_text().strip()
            if any((p/'STOP').exists() for p in [base,ROOT,Path('out/recheck')]):return
            jobs=queue()
            slots=min(cap,capacity(jobs))
            if kind=='faces' and not (Path('out/recheck/frontier-close')/'job.id').exists():slots=0
            if slots and not any(j[1]==name for j in jobs):
                if kind in ('pair','chain'):atomic(base/'plan.json',json.dumps(plan,indent=2))
                if {(j[0],j[2]) for j in jobs}!={(j[0],j[2]) for j in queue()}:continue
                bound=datetime.datetime.fromtimestamp(deadline-60).strftime('%Y-%m-%dT%H:%M:%S')
                job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1',
                     '--no-requeue','--time=25','--deadline='+bound,f'--array=0-{count-1}%{slots}',
                     '-J',name,'-o',str(logs/'%A-%a.log'),*args).split(';')[0]
                assert job.isdigit()
                atomic(receipt,job)
                print(stamp(),kind,job,slots,purpose,flush=True)
                note('frontier-'+kind+'-'+job,f'Job {job} on up to {slots} GPUs. {purpose} [Run logs]({logs.resolve()}).')
                return job
        time.sleep(14)
if __name__=='__main__': print(start(sys.argv[1]))

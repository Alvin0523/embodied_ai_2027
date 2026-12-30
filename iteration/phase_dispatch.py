"""Run a single named diagnostic after Slurm budget, lock and deadline checks."""
import datetime,random,json,time,sys,fcntl
from pathlib import Path
from packing_slots import alive,capacity,queue,shell,note,D,atomic,stamp
from confirm_watch import deadline,S,O
from mv_schedule import pending

def plan():
    source=json.loads((S/'guardedC68.json').read_text())[0]
    assert source.pop('scene_seed') is not None and source['approach']=='fusion2'
    assert source['track_rule']=='continuous' and source['sponge_followup']=='confirm'
    assert source['limit']==3800 and source['pack_mode']=='original' and source['enable_next']
    exclude=set()
    for f in S.glob('*.json'):
        v=json.loads(f.read_text())
        if isinstance(v,list):exclude.update(r.get('scene_seed') for r in v if isinstance(r,dict))
    trial=random.Random(28122026).choice([n for n in range(1000,10000) if n not in exclude])
    return dict(stage='guardedC68',reference=source,ticks=45000,rate=50,prefix=4,scene_seed=trial)
def start(test):
    if not __debug__ or test not in ('full','advance'):raise ValueError(test)
    base=Path('out/recheck')/('phase-'+test)
    logs=base/'logs';logs.mkdir(exist_ok=True,parents=True)
    receipt=base/'job.id'
    name='ecm-'+test+'-dec28' if test=='full' else 'ecm-phase-advance'
    script=Path('pilot/phase-'+test+'.sh')
    assert script.is_file()
    mins=150 if test=='full' else 25
    limit=deadline-60
    with open(D/'match-submit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():return receipt.read_text().strip()
        assert pending() and alive() and not (base/'STOP').exists()
        assert time.time()+60*mins < limit, 'Insufficient remaining reservation window'
        jobs=queue()
        assert not any(j[1]==name for j in jobs)
        cap=min(1 if test=='full' else 7,capacity(jobs))
        assert cap>=1, 'No account capacity'
        stem='%j' if test=='full' else '%A-%a'
        args=['sbatch','--parsable','-p','raus','-c','6' if test=='full' else '4',
              '--mem=88G',f'--time={mins}','--gres=gpu:1','--no-requeue',
              '--deadline='+datetime.datetime.fromtimestamp(limit).strftime('%Y-%m-%dT%H:%M:%S'),
              '-J',name,'-o',str(logs/(stem+'.log'))]
        if test=='full':
            spec=plan()
            if (base/'plan.json').exists():assert json.loads((base/'plan.json').read_text())==spec
            else:atomic(base/'plan.json',json.dumps(spec,indent=2))
            purpose=f"One 45,000-tick local engineering run from a fresh confirmation seed {spec['scene_seed']}, reference C68 fusion2, 50 Hz, prefix four. Not a submission score or a test of the new shadow supervisor."
        else:
            args.append(f'--array=0-7%{cap}')
            purpose='Four paired assisted sponge tests from recorded placement commands. Keep autonomous results separate. A verified post-release point is needed to accept an assisted start.'
        assert {(x[0],x[2]) for x in jobs}=={(x[0],x[2]) for x in queue()}
        job=shell(*args,str(script)).split(';')[0]
        assert job.isdigit()
        atomic(receipt,job)
        print(stamp(),test,job,cap,purpose,flush=True)
        note('phase-'+test+'-'+job,f"Job {job}, up to {cap} GPUs. {purpose} [Run logs]({logs.resolve()}). C-series review remains in place.")
        return job
if __name__=='__main__': print(start(sys.argv[1]))

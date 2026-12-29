"""Independent offline package validation, one finite Slurm array per image.

The evaluator supplies fresh starting poses. The participant's process environment
is rebuilt from its own packaged config, with only a GPU and loopback endpoint.
"""
from pathlib import Path
import sys,datetime,json,hashlib,os,time,fcntl,re,shutil
from feedback_image_trial import checked,run,read,BASE,alive,atomic,stamp,D,LIMIT,shell
from feedback_panel_seeds import ROOT,digest,groups
from hybrid_budget import available,queue

REGISTER='72d2ac883c8cd051488abfb7dfcd09943497dc1287eaeaf06cd7835bfa4349c1'
FILES=('feedback_image_trial.py','feedback_pack_panel.py','feedback_panel_seeds.py',
        'hybrid_benchmark.py')
def reference_files():
    track=Path('ecm2027_sim_track')
    revision=shell('git','-C',str(track),'rev-parse','HEAD').strip()
    # Hash the actual installed script files. Asset links have a per-run layout check.
    sources=shell('git','-C',str(track),'ls-files','--','*.py','*.sh','*.proto').splitlines()
    assert len(sources)>100 and 'robofinals_tasks/chamber_service_task.py' in sources
    code={f:digest(track/f) for f in sources}
    local={f:digest(Path(f)) for f in ['pilot/package_panel.sh','run_sim.sh','chamber_server.local.json',
                                    'iteration/env.sh']}
    local['layout']=digest(Path(read(Path('chamber_server.local.json'))['layout']))
    return dict(revision=revision,evaluator=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
                files=len(code),**local)

def cases(part):
    assert part in ('matched','reserved') and digest(ROOT/'seeds.json')==REGISTER
    s=read(ROOT/'seeds.json')
    assert s['cases']==groups(s['prior'])
    ids=s['cases'][part]
    assert len(ids)==len(set(ids))==(10 if part=='matched' else 20)
    return ids

def paths(tag,part):
    assert __debug__ and re.fullmatch(r'r[0-9]{2}',tag)
    assert part in ('matched','reserved')
    return ROOT/(part+'-'+tag)

def plan(tag,part):
    _,receipt,conf=checked(tag)
    assert receipt['sha256']==read(BASE/tag/'private/verification.json')['archive_sha256']
    return [dict(seed=x,name=part+'-'+str(i),tag=tag,archive_sha256=receipt['sha256'],
                 registration=REGISTER,index=i)for i,x in enumerate(cases(part))]

def submit(tag,part,cap):
    assert __debug__ and 1<=cap<=6
    root=paths(tag,part)
    tests=plan(tag,part)
    with (D/'match-submit.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert alive() and time.time()+51*60<LIMIT and not (ROOT/'STOP').exists()
        if (root/'job.id').exists():
            print('Already submitted',(root/'job.id').read_text());return
        width=min(available(queue()),cap)
        if width<1:
            print('No available GPU slot');return
        assert not any((BASE/tag/t['name']).exists() for t in tests)
        (root/'source').mkdir(parents=True,exist_ok=True)
        copies={}
        for k in FILES:
            src=Path('iteration')/k
            dst=root/'source'/k
            shutil.copyfile(src,dst)
            copies[k]=digest(dst)
            assert copies[k]==digest(src)
        atomic(root/'tests.json',json.dumps(tests,indent=2))
        pin=root/'pin.json'
        evaluator=reference_files()
        control=dict(source=copies,evaluator=evaluator)
        baseline=ROOT/(part+'-reference.json')
        if baseline.is_file():assert control==read(baseline),'Evaluation code changed'
        else:atomic(baseline,json.dumps(control,indent=2))
        atomic(pin,json.dumps(dict(**control,tests=digest(root/'tests.json')),indent=2))
        assert available(queue())>=width
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
            '--time=50','--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(root/'run-%A-%a.log'),f'--array=0-{len(tests)-1}%{width}',
            'pilot/package_panel.sh',part,tag,digest(pin),digest(root/'source/feedback_pack_panel.py')).split(';')[0].strip()
        assert job.isdigit()
        atomic(root/'job.id',job)
        from htx_jobs import record
        record(job,'ecm-hyb-panel-'+part+'-'+tag)
        print(stamp(),job,part,tag,width)
        with Path('log.md').open('a')as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Independent package checks {tag}\n\nHTX array {job} runs {len(tests)} {part} resets through local gRPC with at most {width} concurrent GPUs. Image {tests[0]["archive_sha256"]}, server registration {REGISTER}. End on 13 points, 1400 repeats after the first identical action, 14500 steps or a 2600 second local test bound. Report all outcomes including stopped runs. These are local package checks, not organizer scores.\n')

def worker(tag,part,pin):
    root=paths(tag,part)
    assert __debug__ and alive() and not (ROOT/'STOP').exists()
    assert digest(root/'pin.json')==pin
    obj=read(root/'pin.json')
    assert set(obj['source'])==set(FILES)
    assert obj['evaluator']==reference_files()
    assert read(ROOT/(part+'-reference.json'))==dict(source=obj['source'],evaluator=obj['evaluator'])
    assert all(digest(root/'source'/k)==v for k,v in obj['source'].items())
    assert obj['tests']==digest(root/'tests.json')
    tests=read(root/'tests.json')
    assert tests==plan(tag,part)
    row=int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert 0<=row<len(tests)
    assert os.environ['SLURM_ARRAY_JOB_ID']==(root/'job.id').read_text().strip()
    assert (root/'source/feedback_pack_panel.py').resolve()==Path(__file__).resolve()
    item=tests[row]
    folder=BASE/tag/item['name']
    folder.mkdir(exist_ok=False)
    atomic(folder/'check.json',json.dumps(item,indent=2))
    atomic(folder/'job.id',os.environ['SLURM_JOB_ID'])
    print(stamp(),'test',row,tag,flush=True)
    run(tag,item['name'],item['archive_sha256'])

if __name__=='__main__':
    op,tag,part=sys.argv[1:4]
    if op=='submit':submit(tag,part,int(sys.argv[4]))
    elif op=='worker':worker(tag,part,sys.argv[4])
    elif op=='plan':print(tag,part,len(plan(tag,part)))
    else:raise ValueError('unknown mode')

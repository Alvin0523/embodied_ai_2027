"""Finite Slurm validation of a specific saved G1 checkpoint, without touching the sealed panel."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, re, subprocess, sys, time
from confirm_watch import atomic, read, shell, stamp
from g1_start import ROOT1, LIMIT, D, allowed, sha
from hybrid_budget import available as capacity,queue
P=Path
E=ROOT1/'eval'
DEV=ROOT1/'scenes/development.json'
DIGEST='c04684a95faeb2b1bf3eeaf7b4c88955d8e7689e07e310686e626f628a35d01b'
def digest(f):
    with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def label(name):
    assert __debug__ and re.fullmatch('[a-z0-9-]{2,49}',name)
    return E/name

def submit(name, train, step, mode, cap, ticks=1700, flow=4, prefix=4, *, inspect_only=False):
    root=label(name)
    assert mode in ('exercise','preflight','mini','dev','diagnostic','quick') and 0<cap<=10
    assert 1<=ticks<=45000 and flow in (1,2,4,8,16) and 1<=prefix<=16
    assert sha(DEV)==DIGEST and re.fullmatch('[a-z0-9-]+',train)
    ckpt=ROOT1/'runs'/train/'model'/train/f'checkpoint-{step}'
    assert read(ckpt/'trainer_state.json')['global_step']==step
    paths=list(ckpt.glob('model*.safetensors'))
    assert paths and (ckpt/'processor_config.json').is_file()
    train_spec=read(ROOT1/'runs'/train/'train.json')
    recipe=train_spec.get('recipe','g1')
    assert recipe in ('g1','d6','full-range','mix')
    use_percentiles=recipe=='g1'
    assert read(ckpt/'config.json')['use_percentiles'] is use_percentiles
    assert read(ckpt/'processor_config.json')['processor_kwargs']['use_percentiles'] is use_percentiles
    stats=read(ckpt/'statistics.json')['new_embodiment']
    assert len(stats['action']['control']['min'])==(24 if recipe in ('d6','mix') else 20)
    files=['pilot/g1_eval.sh','iteration/g1_trials.py','iteration/g1_eval.py',
           'galbot_client/g1.py','galbot_client/client.py','galbot_client/actions.py',
           'run_sim.sh','chamber_server.local.json','iteration/g1_start.py','iteration/hybrid_budget.py',
           'ecm2027_sim_track/robofinals/data/assets/Scene/scene04_1.usd']
    if mode=='exercise':files+=['galbot_client/exercise.py']
    files+=['iteration/g1d6_codec.py','galbot_client/__init__.py','galbot_client/__main__.py']
    if mode in ('diagnostic','quick'):
        files+=['iteration/g1_dev.py','iteration/g1_dev_metrics.py','iteration/g1_dev_prepare.py','out/recheck/g1-dev/eval-only/index.json']
        if recipe=='mix': files+=['iteration/g1_open_dev.py','out/recheck/g1-open/mix-stats.json']
        assert not P('out/recheck/g1-dev/scores',name).exists()
    pins={k:sha(k) for k in files}
    ck={str(p):digest(p) for p in sorted(paths)}
    for p in sorted([*ckpt.glob('*.json'),*ckpt.glob('processor/*.json')]):
        ck[str(p)]=digest(p)
    source_ckpt=ckpt
    if not inspect_only:
        # Protect each selected weight shard against Trainer's rolling checkpoint cleanup.
        pinned=ROOT1/'selected'/train/ckpt.name
        pinned.mkdir(parents=True,exist_ok=True)
        saved={}
        for k,h in ck.items():
            p=P(k)
            dst=pinned/p.relative_to(ckpt)
            dst.parent.mkdir(exist_ok=True)
            try:os.link(p,dst)
            except FileExistsError:
                if not dst.samefile(p):assert digest(dst)==h
            saved[str(dst)]=h
        ckpt=pinned
        ck=saved
    ckhash=hashlib.sha256(json.dumps(ck,sort_keys=True).encode()).hexdigest()
    variant=f'{train}-{step}-flow{flow}'
    base=dict(variant=variant,checkpoint=str(ckpt),source_checkpoint=str(source_ckpt),sha256=ckhash,prefix=prefix,flow_steps=flow,steps=ticks,rate=50)
    scenes=read(DEV)['scenes']
    assert len(scenes)==len(set(scenes))==20
    if mode in ('exercise','diagnostic','quick'):
        groups=[[]]
    else:
        indices={'preflight':[0,1],'mini':[0,1,2,5,6,7],'dev':range(20)}[mode]
        rows=[dict(base,scene=scenes[i],rng=611+i) for i in indices]
        groups=[rows[i:i+2] for i in range(0,len(rows),2)]
    spec=dict(mode=mode,recipe=recipe,base=base,groups=groups,sources=pins,weights=ck,development_sha256=DIGEST)
    minutes=18 if mode in ('exercise','diagnostic','quick') else min(710,15+(ticks+109)//110)
    if inspect_only:return spec
    root.mkdir(parents=True,exist_ok=True)
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'job.id').exists():
            print("Previously submitted",(root/'job.id').read_text())
            return
        assert allowed(root) and time.time()+60*(minutes+2)<LIMIT
        slots=min(cap,len(groups),capacity(queue()))
        assert slots>=1
        plan=root/'plan.json'
        atomic(plan,json.dumps(spec,indent=2))
        pin=sha(plan)
        assert capacity(queue())>=slots and allowed(root)
        job=shell('sbatch','--parsable','-p','raus','--nodes=1','--ntasks=1','--cpus-per-task=10',
            '--mem=100G','--gres=gpu:1','--no-requeue','--time='+str(minutes),
            '--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            f'--array=0-{len(groups)-1}%{slots}','-J','htx',
            '-o',str(root/'%A-%a.log'),'pilot/g1_eval.sh',name,pin).strip().split(';')[0]
        assert job.isdigit()
        atomic(root/'job.id',job)
        from htx_jobs import record
        record(job,'ecm-g1eval-'+name)
        with P('log.md').open('a') as fp:
            fcntl.flock(fp,fcntl.LOCK_EX)
            fp.write(f'\n### {stamp()} · NVIDIA {variant} {mode}\n\nJob {job} uses up to {slots} GPUs with pinned weights {ckhash[:12]}. Check batched policy behavior or independent first-reset scenes using the public interface. No sensor masking, scorer feedback, action substitution or assisted restarts. [Plan]({plan.resolve()})\n')
        print(stamp(),job,slots,name,ckhash)

def worker(name,pin):
    root=label(name)
    job=os.environ['SLURM_ARRAY_JOB_ID']
    idx=os.environ['SLURM_ARRAY_TASK_ID']
    assert allowed(root) and len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    assert (root/'job.id').read_text().strip()==job and sha(root/'plan.json')==pin
    spec=read(root/'plan.json')
    assert all(sha(path)==value for path,value in spec['sources'].items())
    assert all(digest(P(path))==value for path,value in spec['weights'].items())
    cases=spec['groups'][int(idx)]
    folder=(root/job/idx).resolve()
    folder.mkdir(parents=True)
    atomic(folder/'cases.json',json.dumps(cases))
    project=P.cwd()
    base=spec['base']
    cosmos=project/'.cache/hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561'
    (folder/'nvidia').mkdir()
    (folder/'nvidia/Cosmos-Reason2-2B').symlink_to(cosmos,target_is_directory=True)
    nvidia=project/ROOT1/'Isaac-GR00T'
    python=nvidia/'.venv/bin/python'
    env={k:v for k,v in os.environ.items() if k not in ['VIRTUAL_ENV','ECM_CHECKPOINT']}
    deps=[project,project/'ecm2027_sim_track',project/ROOT1/'client-deps',nvidia,project/'iteration']
    libs=str(project/ROOT1/'codec/.pixi/envs/default/lib')
    old=env.get('LD_LIBRARY_PATH','')
    env.update(PYTHONPATH=os.pathsep.join(map(str,deps)),G1_PROJECT=str(project),G1_OLD_LIB=old,
        PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',LD_LIBRARY_PATH=libs+(':'+old if old else ''),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',
        NO_ALBUMENTATIONS_UPDATE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
        HF_HUB_CACHE=str(project/'.cache/hub'),HF_HOME=str(project/'.cache/hf'))
    if spec['mode'] in ('diagnostic','quick'):
        entry='iteration/g1_open_dev.py' if spec['recipe']=='mix' else 'iteration/g1_dev.py'
        args=[python,'-Bu',project/entry,'--checkpoint',project/base['checkpoint'],
            '--name',name,'--batch','8','--seed','2519','--flow-steps',str(base['flow_steps'])]
        if spec['mode']=='quick':args+=['--quick']
        subprocess.run(args,env=env,cwd=project,check=True)
        path=project/'out/recheck/g1-dev/scores'/name/'summary.json'
        data=read(path)
        assert data['split']=='dev' and data['evaluation_only'] and data['seed']==2519
        atomic(folder/'summary.json',json.dumps(dict(kind='diagnostic',passed=True,path=str(path),sha256=sha(path))))
        return
    if spec['mode']=='exercise':
        subprocess.run([python,'-Bu','-m','galbot_client.exercise',project/base['checkpoint'],
            '--device','cuda:0','--seed','2027','--steps',str(base['flow_steps']),
            '--dataset',project/'out/recheck/g1-data/train-v2'],env=env,cwd=folder,check=True)
        atomic(folder/'summary.json',json.dumps(dict(kind='exercise',passed=True)))
        return
    started=time.monotonic()
    children=[]
    for side,case in enumerate(cases):
        if side:time.sleep(2)
        xd=P(os.environ['XDG_RUNTIME_DIR'])/str(side)
        xd.mkdir(mode=0o700)
        with (folder/f'scene-{side}.log').open('xb') as log:
            child=subprocess.Popen([python,'-Bu',project/'iteration/g1_eval.py',folder/str(side),str(side)],
                env=dict(env,XDG_RUNTIME_DIR=str(xd)),cwd=folder,stdout=log,stderr=subprocess.STDOUT)
            children.append(child)
            print(side,child.pid,case['scene'])
    codes=[child.wait() for child in children]
    if any(codes):raise RuntimeError(f'Cases exited {codes}')
    data=[read(folder/str(side)/'summary.json') for side in range(len(cases))]
    assert [d['scene'] for d in data]==[s['scene'] for s in cases]
    res=dict(cases=data,study='pair',elapsed=time.monotonic()-started)
    atomic(folder/'summary.json',json.dumps(res,indent=2))
    print(res)

if __name__=='__main__':
    if sys.argv[1]=='--worker':worker(*sys.argv[2:])
    elif sys.argv[1]=='--inspect':
        spec=submit('dryrun',sys.argv[2],int(sys.argv[3]),'dev',1,inspect_only=True)
        print(spec['base'],len(spec['groups']))
    else:submit(*sys.argv[1:3],int(sys.argv[3]),sys.argv[4],*map(int,sys.argv[5:]))

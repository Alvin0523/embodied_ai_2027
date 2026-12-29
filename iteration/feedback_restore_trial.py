"""Prepare one isolated physics-restore diagnostic. No learned-policy metrics."""
import datetime,hashlib,json,fcntl,os,re,sys,time
from pathlib import Path
import numpy as np
from confirm_watch import atomic,stamp,shell
from hybrid_benchmark import isolated_scene
from hybrid_budget import available,queue
from hybrid_launch import D,alive,LIMIT,H
from htx_jobs import record
P=H.parent/'contact-parity'
def prepare(label):
    assert __debug__ and re.fullmatch('[a-z0-9-]+',label)
    source=H/'whole-client/101426/2'
    score=json.loads((source/'summary.json').read_text())
    assert not(score['unsupported']or score['assisted']or score['premature'])
    assert score['score']==13 and score['steps']==8463 and score['scene']==4314 and score['rate']==50
    events,=source.glob('run/episodes/*/*/episode_000000/events.jsonl')
    values=[r['values']for r in (json.loads(line) for line in events.open()) if r['type']=='action']
    cmd=np.array(values,dtype=np.float32)
    with np.load(source/'trace.npz',allow_pickle=False)as z:assert np.array_equal(cmd,z['cmd'])
    cuts=[1232,1984,2040,2244]
    arr=cmd[:max(cuts)+48].copy()
    for sl in (slice(3,7),slice(10,14)):
        arr[:,sl]/=np.linalg.norm(arr[:,sl].astype('d'),axis=1,keepdims=True)
    assert np.max(abs(arr-cmd[:len(arr)]))<1e-5 and np.isfinite(arr).all()
    folder=(P/label).resolve()
    cfg=json.loads(Path('chamber_server.local.json').read_text())
    assert cfg['num_envs']==1 and cfg['physics_backend']=='physx' and cfg['replay_cfgs']['add_camera_to_observation']
    cfg['seed']=score['scene']
    folder.mkdir(exist_ok=False,parents=True)
    isolated_scene(Path.cwd().resolve(),folder,cfg)
    atomic(folder/'local-scene.json',json.dumps(cfg,indent=2))
    np.save(folder/'commands.npy',arr,allow_pickle=False)
    sha=hashlib.sha256((folder/'commands.npy').read_bytes()).hexdigest()
    atomic(folder/'trial.json',json.dumps(dict(sha256=sha,cuts=cuts,source='101426_2',category='assisted_parity',seed=cfg['seed'])))
    print('Inputs match',len(arr),sha)
def submit(label):
    assert __debug__ and re.fullmatch('[a-z0-9-]+',label)
    root=P/label
    assert (root/'trial.json').is_file()
    with (D/'match-submit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert alive() and time.time()+31*60<LIMIT
        if (root/'job.id').exists():
            print('Already submitted');return
        if available(queue())<1:
            print('No available reservation');return
        source=Path('iteration/feedback_physics_parity.py')
        dest=root/'check.py'
        dest.write_bytes(source.read_bytes())
        sha=hashlib.sha256(dest.read_bytes()).hexdigest()
        assert available(queue())>=1
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=78G','--gres=gpu:1','--no-requeue',
            '--time=30','--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(root/'local-%j.log'),'pilot/contact_parity.sh',label,sha).split(';')[0].strip()
        assert job.isdigit()
        atomic(root/'job.id',job)
        record(job,'ecm-parity-'+label)
        print(stamp(),job,label)
        with Path('log.md').open('a')as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Held contact diagnostic {label}\n\nJob {job} compares uninterrupted physics with four restored states, three repetitions per mode. Uses an existing local action record in a separate diagnostic scene. No policy access, training or score. These branches are excluded from autonomous metrics.\n')
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='submit':submit(sys.argv[2])
    else:raise ValueError('unknown operation')

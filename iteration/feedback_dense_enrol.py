"""Prepare and run a finite training-only reset intervention under the account GPU budget."""
import datetime,hashlib,json,fcntl,re,sys,time
from pathlib import Path
from confirm_watch import atomic,stamp,shell
from hybrid_benchmark import isolated_scene
from hybrid_budget import available,queue
from hybrid_launch import D,alive,LIMIT,H
from htx_jobs import record

P=H.parent/'contact-parity'

def freeze(folder):
    def pin(name):
        return hashlib.sha256((folder/name).read_bytes()).hexdigest()
    def copy(name,changes=None,output=None):
        src=(Path('iteration')/name).read_text()
        for key,val in (changes or {}).items():
            assert src.count(key)==1
            src=src.replace(key,val)
        dst=output or name
        atomic(folder/dst,src)
        return pin(dst)
    helper=copy('feedback_physics_parity.py')
    reader=copy('feedback_expert_parity.py',{'REPLACE_HELPER_SHA256':helper})
    selector=copy('feedback_dense_select.py')
    return copy('feedback_dense_training.py',{'REPLACE_TRIAL_DIGEST':pin('trial.json'),
        'REPLACE_EXPERT_DIGEST':reader,'REPLACE_SELECTION_DIGEST':selector},'check.py')

def prepare(label):
    from feedback_dense_select import scan,choose,check_source,REVISION
    count,rows=scan()
    cases=choose(rows)
    assert len(cases)==len(set(r['sha256']for r in cases))==16
    for r in cases:check_source(r)
    cfg=json.loads(Path('chamber_server.local.json').read_text())
    assert cfg['num_envs']==1 and cfg['physics_backend']=='physx' and cfg['replay_cfgs']['add_camera_to_observation']
    assert cfg['enable_full_local_scene']
    cfg['seed']=0
    folder=(P/label).resolve()
    folder.mkdir(exist_ok=False,parents=True)
    isolated_scene(Path.cwd().resolve(),folder,cfg)
    atomic(folder/'local-scene.json',json.dumps(cfg,indent=2))
    spec=dict(category='assisted_dense_train',revision=REVISION,split='train',cases=cases,
              failures=dict(count),eligible=len(rows),heading_threshold_rad=.8,
              action='right wrist height 6 mm lower, smooth 16-step ramps',
              outcome='at least 25 positive-Y ticks in 80, no grip loss, free approach valid',
              repeats=2,episode_count=len(cases),full_scene=True,seed=0)
    atomic(folder/'trial.json',json.dumps(spec,indent=2))
    digest=freeze(folder)
    atomic(folder/'check.sha',digest)
    print('training eligible',len(rows),'selected',[r['episode'] for r in cases],digest)

def submit(label):
    root=P/label
    assert (root/'trial.json').is_file()
    with (D/'match-submit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert alive() and time.time()+31*60<LIMIT
        if (root/'job.id').exists():
            print('Already submitted');return
        if available(queue())<1:
            print('No available reservation');return
        sha=(root/'check.sha').read_text().strip()
        assert sha==hashlib.sha256((root/'check.py').read_bytes()).hexdigest()
        assert available(queue())>=1
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=78G','--gres=gpu:1','--no-requeue',
            '--time=30','--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(root/'local-%j.log'),'pilot/contact_parity.sh',label,sha).split(';')[0].strip()
        assert job.isdigit()
        atomic(root/'job.id',job)
        record(job,'ecm-parity-'+label)
        print(stamp(),job,label,flush=True)
        with Path('log.md').open('a')as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Diverse free approach test {label}\n\nJob {job} runs 16 distinct training demonstrations with held-sponge free space cuts and two comparisons per episode in reverse order. Compare recorded controls and a smooth 6 mm lower right-hand trajectory. Predeclare 25 consecutive measured contact steps during an 80-step window plus retention. Keep all readback, drift and failed grip diagnostics. No participant, score or evaluation reset used.\n')

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and re.fullmatch('train-height-[a-z0-9-]+',sys.argv[2])
    {'prepare':prepare,'submit':submit}[sys.argv[1]](sys.argv[2])

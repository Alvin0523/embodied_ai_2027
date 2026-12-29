"""Enrol one training demonstration for assisted contact testing.  No learned-policy metrics."""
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
    import h5py
    assert label.startswith('train103-')
    folder=(P/label).resolve()
    case=Path('out/recheck/generalist-train-original/103')
    origin=json.loads((case/'source.json').read_text())
    raw=case/'galbot_success.hdf5'
    sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    assert origin['episode']==103 and origin['split']=='train'
    assert origin['revision']=='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
    assert origin['files'][raw.name]['sha256']==sha=='091cd3899cad649a8f51d3ab4e9ad2357c3e498888473bec9999a1330b449984'
    cuts=[1396,1489,2976,3088]
    with h5py.File(raw)as f:
        d=f['data/demo_0']
        a=d['actions'][()]
        params=json.loads(f['data'].attrs['env_args'])
        assert a.shape==(4812,20)and np.isfinite(a).all()
        assert np.array_equal(a[:-1],d['obs/actions'][1:])
        assert params['enable_full_local_scene']==False
        for k in ('pos','vel','effort'):
            targets=d['joint_targets/joint_'+k+'_target'][()]
            assert targets.shape==(4812,308)and np.isfinite(targets).all()
        assert np.max(abs(d['joint_targets/joint_vel_target'][:,232:236]-d['processed_actions'][:,16:]))<.00001
        for i in cuts:
            g=d['states/articulation/robot/joint_position'][i-1,69]
            assert .85<g<1.665
    cfg=json.loads(Path('chamber_server.local.json').read_text())
    assert cfg['num_envs']==1 and cfg['physics_backend']=='physx'and cfg['replay_cfgs']['add_camera_to_observation']
    cfg['seed']=params['seed']
    assert cfg['enable_full_local_scene'] and cfg['seed']==0
    folder.mkdir(exist_ok=False,parents=True)
    isolated_scene(Path.cwd().resolve(),folder,cfg)
    atomic(folder/'local-scene.json',json.dumps(cfg,indent=2))
    spec=dict(source=str(raw),sha256=sha,cuts=cuts,category='assisted_expert_parity',
              full_scene=cfg['enable_full_local_scene'],seed=cfg['seed'],split=origin['split'],span=48)
    atomic(folder/'trial.json',json.dumps(spec,indent=2))
    print('Train only',len(a),len(cuts),sha)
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
        source=Path('iteration/feedback_expert_parity.py')
        dest=root/'check.py'
        core=source.with_name('feedback_physics_parity.py')
        target=root/core.name
        target.write_bytes(core.read_bytes())
        pin=hashlib.sha256(target.read_bytes()).hexdigest()
        dest.write_text(source.read_text().replace('REPLACE_HELPER_SHA256',pin))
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
            log.write(f'\n### {stamp()} · Held contact diagnostic {label}\n\nJob {job} checks the physical fidelity of raw expert controls, four restorations with and without the previous drive targets and three preparations of a final-wall hold from 96, 32 or zero approach ticks. Only training demonstration 103 is read. Uses an isolated evaluation-format simulator. No policy training, assessment, or score during this diagnostic.\n')
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='submit':submit(sys.argv[2])
    else:raise ValueError('unknown operation')

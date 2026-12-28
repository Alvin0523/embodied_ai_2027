"""Produce locked training-only GR00T vision caches from measured offline pose restores."""
from pathlib import Path
import os,sys,time,json,subprocess,shutil
from night_generalist_render import PROJECT,TRACK,PY,ROOT,CODE,SCENE,sha,envvars,emit
V2=ROOT/'v2'
NIGHT=ROOT.parent/'night-generalist-render-v2'
ENTRY=CODE/'generalist_render_batch_isaac.py'
CK=PROJECT/'pilot/batch-1798098725/checkpoints/001000/pretrained_model'
MODEL=CK/'model.safetensors'
MODEL_SHA='7221528e830f4c79d788edfbb36fcb9d8392537fcbf5980543f1a6aaab1474fc'
def plan():
    files=[ENTRY,Path(__file__).resolve(),SCENE,TRACK/'robofinals/applications/replay/entrypoints/replay_main_local.py',
          TRACK/'robofinals/applications/replay/driver.py',TRACK/'robofinals/distributed/chamber_schema.py',
          V2/'input/source.json',PROJECT/'out/finish/head.json',PROJECT/'eval_galbot.py',PROJECT/'train_galbot.py',
          PROJECT/'pilot/batch1_16/meta/tasks.parquet',CK/'config.json',CK/'policy_preprocessor.json',
          *CK.glob('policy_preprocessor*.safetensors')]
    files.extend(CODE/(k+'.py') for k in ('night_generalist_render','generalist_render_features','generalist_render_alignment',
           'generalist_render_assess','generalist_render_prepare','generalist_render_batch',
           'generalist_approach','generalist_dense','generalist_edges','ground_native','ground_data','joint_features','joint_data'))
    files.extend(V2/'input'/str(i)/name for i in range(2) for name in ['states.hdf5','reference.npz'])
    digest={str(p.relative_to(PROJECT)):sha(p) for p in files}
    assert MODEL.stat().st_size==12576215312
    return [dict(kind='render',name='train-only-pose-v2-'+str(i),partition=i,source='train',episode=1,
         grid=grid,profile='STATE',actions=False,training=1024,heldout=128,excluded_renders=22,
         source_control_frames=11,model_sha=MODEL_SHA,files=digest) for i,grid in enumerate(['upstream_replay','unmodified_local'])]
def same():
    assert json.loads((V2/'plan.json').read_text())==json.loads((NIGHT/'plan.json').read_text())==plan()
def check(write=False):
    assert __debug__
    if write:assert not (NIGHT/'job.id').exists()
    subprocess.run([str(PY),'-Bu',str(CODE/'generalist_render_batch.py'),'--check'],cwd=TRACK,env=envvars(),check=True)
    spec=plan()
    for p in spec[0]['files']:
        if p.endswith('.py'):compile((PROJECT/p).read_text(),p,'exec')
    import torch,numpy as np
    from generalist_render_features import load,labels,ridge,bundle,CAMS
    from generalist_approach import read_first
    torch.set_num_threads(1)
    base=PROJECT/'out/joint-pilot'
    old=load(base/'features/001.pt')
    for c in CAMS:assert len(read_first(base/'frames/001.npz',c,8))==8
    # CPU exercise of tensor shapes and readout math only using existing training features.
    with np.load(V2/'input/0/reference.npz') as z:
        root=z['requested_root_xyzw'];tick=z['source_observation']
        lab=labels(root,tick)
        assert (lab['se2'][:,:2].abs()<.1).all() and lab['se2'][:,2].abs().max()<.175
        split=[]
        for group in ['train','heldout','nominal']:
            ids=np.flatnonzero(z['kind']==group)[::8][:40]
            inputs=bundle({k:old[k] for k in ('raw','vl','att','image','state')},torch.arange(len(ids)))
            split.append((inputs,labels(root[ids],tick[ids])))
        smoke,pred=ridge(*split)
        assert all(torch.isfinite(v).all() for v in pred.values())
    if write:
        NIGHT.mkdir(exist_ok=True)
        emit(V2/'plan.json',spec);emit(NIGHT/'plan.json',spec)
    same()
    print('Verified split, support, labels, real train token read path and output shape. No GPU used.',flush=True)
def worker():
    from night_start import allowed
    assert __debug__ and os.environ['ECM_EXPERIMENT']==NIGHT.name
    assert Path(os.environ['ECM_CHECKPOINT']).resolve()==CK
    job=os.environ['SLURM_ARRAY_JOB_ID'];part=os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and part in ('0','1') and (NIGHT/'job.id').read_text().strip()==job
    assert allowed(NIGHT) and allowed(ROOT) and allowed(V2)
    same()
    run=V2/job/part;summary=NIGHT/job/part
    run.mkdir(parents=True);summary.mkdir(parents=True)
    folder=run/'scene';folder.mkdir()
    layout=folder/SCENE.name;shutil.copyfile(SCENE,layout)
    for sub in SCENE.parent.iterdir():
        if sub.is_dir():(folder/sub.name).symlink_to(sub.resolve(),target_is_directory=True)
    kit='--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16'
    cmd=[str(PY),'-Bu',str(ENTRY),'--replay_mode','state','--record','--headless','--device','cpu','--enable_cameras',
         '--enable_full_local_scene','--dataset_file',str(V2/'input'/part/'states.hdf5'),'--layout',str(layout),'--kit_args='+kit]
    start=time.perf_counter()
    subprocess.run(cmd,cwd=TRACK,env=envvars(),check=True,timeout=470)
    assert allowed(NIGHT) and allowed(ROOT) and allowed(V2)
    assert sha(MODEL)==MODEL_SHA
    from generalist_render_features import extract
    report=extract(run,part)
    same()
    report.update(kind='render',split='train',episode=1,job=job,partition=int(part),wall_seconds=time.perf_counter()-start,
               directory=str(run),capture_sha256=sha(run/'capture.npz'),model_sha=MODEL_SHA,
               plan_sha=sha(V2/'plan.json'),training=1024,heldout=128,grid=plan()[int(part)]['grid'])
    emit(run/'summary.json',report);emit(summary/'summary.json',report)
    print('Published locked training-only observer cache',run,'readout',report['readout'],flush=True)
if __name__=='__main__':
    if sys.argv[1:] in (['--plan'],['--check']):check(sys.argv[1]=='--plan')
    elif not sys.argv[1:]:worker()
    else:raise ValueError('Expected --plan, --check or scheduled worker')

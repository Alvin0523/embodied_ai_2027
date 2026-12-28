"""Finite offline train-only observation probe. --plan/--check neither imports Isaac Sim nor requests a GPU."""
from pathlib import Path
import os,sys,time,json,hashlib,shutil,subprocess
PROJECT=Path(__file__).resolve().parents[1]
TRACK=PROJECT/'ecm2027_sim_track'
PY=TRACK/'.venv/bin/python'
ROOT=PROJECT/'out/recheck/generalist-render'
NIGHT=ROOT.parent/'night-generalist-render'
SCENE=TRACK/'robofinals/data/assets/Scene/scene04_1.usd'
CODE=PROJECT/'iteration'
ENTRY=CODE/'generalist_render_isaac.py'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,default=lambda x:x.tolist(),allow_nan=False)+'\n')
    tmp.replace(path)
def envvars():
    env=dict(os.environ)
    for k in ('DISPLAY','XAUTHORITY','VIRTUAL_ENV','PYTHONHOME'):env.pop(k,None)
    site=PROJECT/'.cache/tk-local/usr/lib'
    pp=[TRACK,TRACK/'vendor/isaaclab_arena',site/'python3.12',site/'python3.12/lib-dynload']
    env.update(PYTHONPATH=os.pathsep.join(map(str,pp)),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        HEADLESS='1',OMNI_KIT_ACCEPT_EULA='YES',TMPDIR=str(PROJECT/'.cache/tmp'),
        XDG_CACHE_HOME=str(PROJECT/'.cache/xdg'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['LD_LIBRARY_PATH']=os.pathsep.join([str(site/'x86_64-linux-gnu'),str(site),env.get('LD_LIBRARY_PATH','')]).rstrip(':')
    return env
def files():
    p=[CODE/'generalist_render_prepare.py',CODE/'generalist_render_assess.py',ENTRY,Path(__file__).resolve(),
       SCENE,TRACK/'robofinals/applications/replay/entrypoints/replay_main_local.py',
       TRACK/'robofinals/applications/replay/driver.py',TRACK/'robofinals/distributed/chamber_schema.py',
       ROOT/'input/states.hdf5',ROOT/'input/reference.npz',ROOT/'input/source.json']
    return {str(k.relative_to(PROJECT)):sha(k) for k in p}
def plan():
    return [dict(kind='render',name='train001-pose-observation-probe',split='train',episode=1,rows=40,
          pairs=32,profile='STATE',full_scene=True,actions=False,files=files())]
def check(write=False):
    assert __debug__ and PY.is_file()
    if write:assert not (NIGHT/'job.id').exists()
    subprocess.run([str(PY),'-Bu',str(CODE/'generalist_render_prepare.py'),'--check'],cwd=TRACK,env=envvars(),check=True)
    from generalist_render_assess import self_test
    self_test()
    expected=plan()
    for p in expected[0]['files']:
        if p.endswith('.py'):compile((PROJECT/p).read_text(),p,'exec')
    if write:
        NIGHT.mkdir(exist_ok=True)
        emit(ROOT/'plan.json',expected)
        emit(NIGHT/'plan.json',expected)
    assert expected==json.loads((NIGHT/'plan.json').read_text())==json.loads((ROOT/'plan.json').read_text())
    print('Offline plan verified',NIGHT/'plan.json',flush=True)
def worker():
    from night_start import allowed
    assert __debug__ and os.environ['ECM_EXPERIMENT']==NIGHT.name and allowed(NIGHT) and allowed(ROOT)
    job=os.environ['SLURM_ARRAY_JOB_ID']
    assert job.isdigit() and os.environ['SLURM_ARRAY_TASK_ID']=='0'
    assert (NIGHT/'job.id').read_text().strip()==job
    assert plan()==json.loads((NIGHT/'plan.json').read_text())==json.loads((ROOT/'plan.json').read_text())
    run=ROOT/job/'0';summary=NIGHT/job/'0'
    run.mkdir(parents=True);summary.mkdir(parents=True)
    # Upstream writes a derived _enabled.usd beside the scene. Keep that sandboxed to this render.
    folder=run/'scene';folder.mkdir()
    layout=folder/SCENE.name
    shutil.copyfile(SCENE,layout)
    for sub in SCENE.parent.iterdir():
        if sub.is_dir():(folder/sub.name).symlink_to(sub.resolve(),target_is_directory=True)
    kit='--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16'
    cmd=[str(PY),'-Bu',str(ENTRY),'--replay_mode','state','--record','--headless','--device','cpu','--enable_cameras',
         '--enable_full_local_scene','--dataset_file',str(ROOT/'input/states.hdf5'),'--layout',str(layout),'--kit_args='+kit]
    start=time.perf_counter()
    print('Offline render for train episode 1, 40 state-only rows',run,flush=True)
    subprocess.run(cmd,cwd=TRACK,env=envvars(),check=True,timeout=540)
    assert allowed(ROOT) and plan()==json.loads((ROOT/'plan.json').read_text())
    from generalist_render_assess import analyze
    report=analyze(run)
    report.update(kind='render',split='train',episode=1,job=job,wall_seconds=time.perf_counter()-start,
               directory=str(run),capture_sha256=sha(run/'capture.npz'))
    emit(run/'summary.json',report);emit(summary/'summary.json',report)
    print((run/'summary.json').read_text(),flush=True)
    assert report['pose_pass'] and report['rgb_pass'],'Inspect the recorded diagnostic before any training.'
if __name__=='__main__':
    if sys.argv[1:] in (['--plan'],['--check']):check(sys.argv[1]=='--plan')
    elif not sys.argv[1:]:worker()
    else:raise ValueError('Expected --plan, --check, or scheduled execution only')

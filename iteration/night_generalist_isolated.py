"""Isolated recovery for one failed diagnostic. No commands or observations from the failed run."""
from pathlib import Path
import argparse,ast,json,os,random,shutil,socket,subprocess,sys,time
import numpy as np
from night_generalist_handoff import (PROJECT,TRACK,CODE,PY,SCENE,SOURCE,Guard,load_model,
    prime,serve,envvars,test_wire,folder_root,sha,emit,model_file)
ENTRY=CODE/'generalist_demo_late_private_isaac.py'

def check(args):
    base=folder_root(args.source);root=folder_root(args.name)
    assert __debug__ and PY.is_file() and base!=root
    if args.plan:assert not (root/'job.id').exists()
    job=(base/'job.id').read_text().strip()
    assert job.isdigit() and args.index>=0
    log=base/'logs'/f'{job}-{args.index}.log'
    dispatch=json.loads((base/'dispatch.json').read_text())
    assert sha(base/'plan.json')==dispatch['plan_hash']
    entry=CODE/(dispatch['script']+'.py')
    assert sha(entry)==dispatch['entry_hash']
    original=json.loads((base/'plan.json').read_text())[args.index]
    src=base/job/str(args.index)
    assert not (src/'summary.json').exists() and not (src/'readback.json').exists()
    assert 'EOFError: Local late-skill peer closed' in log.read_text()
    assert original['kind']=='late' and original['assisted'] and not original['official']
    inputs={}
    for name,digest in original['inputs'].items():
        path=PROJECT/name;assert sha(path)==digest
        dst=root/path.relative_to(base)
        if args.plan:
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dst)
        assert sha(dst)==digest
        inputs[str(dst.relative_to(PROJECT))]=digest
    evidence=dict(job=int(job),index=args.index,experiment=base.name,
        source_log=str(log.relative_to(PROJECT)),log_hash=sha(log),source_plan_hash=dispatch['plan_hash'],
        state_readback=False,policy_steps=0,earlier_failure='Child closed before first observation during Isaac initialization',
        change='Private recorder output directory and child exception logging before shutdown. No new policy or physics settings.')
    if args.plan:emit(root/'provenance.json',evidence)
    assert json.loads((root/'provenance.json').read_text())==evidence
    files=dict(original['files'])
    more=[Path(__file__).resolve(),ENTRY,CODE/'night_generalist_handoff.py',entry,
       base/'plan.json',base/'dispatch.json',root/'provenance.json',log]
    for p in more:files[str(p.relative_to(PROJECT))]=sha(p)
    for rel,digest in {**files,original['checkpoint']:original['sha256']}.items():
        path=PROJECT/rel
        assert sha(path)==digest,path
        if rel.endswith('.py'):compile(path.read_text(),rel,'exec')
    test_wire()
    row=dict(original,files=files,inputs=inputs,retry_of=evidence)
    assert all(row[k]==original[k] for k in original if k not in ('files','inputs'))
    if args.plan:emit(root/'plan.json',[row])
    assert [row]==json.loads((root/'plan.json').read_text())
    print('One isolated recovery verified',row['name'],row['steps'],root,'prior job',job,flush=True)
def worker():
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    from night_start import allowed
    from eval_galbot import ck,task
    ROOT=folder_root(os.environ["ECM_EXPERIMENT"])
    start=time.monotonic()
    assert __debug__ and allowed(ROOT) and allowed(ROOT.parent/'generalist') and os.environ['ECM_EXPERIMENT']==ROOT.name
    job,index=os.environ['SLURM_ARRAY_JOB_ID'],os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and index.isdigit() and (ROOT/'job.id').read_text().strip()==job
    spec=json.loads((ROOT/'plan.json').read_text())[int(index)]
    assert spec['kind']=='late' and spec['probe'] in ('carry','closure','sponge','replacement')
    if spec['probe'] in ('carry','closure'):
        from generalist_demo_late_handoff_audit import report
    else:
        from generalist_demo_late_audit import report
    assert spec['assisted'] and not spec['official']
    for k,v in {**spec['inputs'],**spec['files'],spec['checkpoint']:spec['sha256']}.items():
        assert sha(PROJECT/k)==v,k
    assert str(ck)==spec['base'] and spec['rate']==50 and spec['prefix']==4
    folder=ROOT/job/index;folder.mkdir(parents=True)
    dst=ROOT/'input'/f"{spec['episode']:03d}-{spec['start']}"
    scene=folder/'scene';scene.mkdir()
    layout=scene/SCENE.name;shutil.copyfile(SCENE,layout)
    for sub in SCENE.parent.iterdir():
        if sub.is_dir():(scene/sub.name).symlink_to(sub.resolve(),target_is_directory=True)
    kit='--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16'
    args=[str(PY),'-Bu',str(ENTRY),'--replay_mode','action','--record','--headless','--device','cpu',
         '--enable_cameras','--enable_full_local_scene','--dataset_file',str(dst/'snapshot.hdf5'),
         '--layout',str(layout),'--kit_args='+kit]
    random.seed(spec['rng']);np.random.seed(spec['rng']);torch.manual_seed(spec['rng'])
    print('Isolated physical diagnostic only',spec['name'],task,flush=True)
    Model=load_model(spec['module'])
    torch.backends.cuda.matmul.allow_tf32=False
    policy=Model(Path(spec['checkpoint']),prefix=4)
    assert policy.expert.spec['name']==spec['variant']
    assert policy.expert.h.action_decoder.layer2.W[10,:,24:].count_nonzero()==0
    assert policy.expert.h.action_decoder.layer2.b[10,24:].count_nonzero()==0
    prior=prime(policy,dst)
    torch.manual_seed(spec['rng'])
    parent,child=socket.socketpair()
    with parent,child:
        parent.settimeout(400.)
        env=envvars();env['LATE_POLICY_FD']=str(child.fileno())
        proc=subprocess.Popen(args,env=env,cwd=TRACK,pass_fds=(child.fileno(),))
        child.close()
        try:
            serve(Guard(parent,ROOT),folder,policy,prior,spec['steps'])
            assert proc.wait(timeout=90)==0
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=18)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    summary=report(folder,spec)
    summary.update(retry_of=spec['retry_of'],private_recorder=True,model_module=spec['module'],
        controller='single GR00T after restoration',wall_seconds=time.monotonic()-start,prompt=task,anchor_job=spec['anchor_job'])
    emit(folder/'summary.json',summary)
    print((folder/'summary.json').read_text(),flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:worker()
    else:
        parser=argparse.ArgumentParser()
        mode=parser.add_mutually_exclusive_group(required=True)
        mode.add_argument('--plan',action='store_true')
        mode.add_argument('--check',action='store_true')
        parser.add_argument('--name',default='night-generalist-handoff-delayed-retry')
        parser.add_argument('--source',default='night-generalist-handoff-delayed')
        parser.add_argument('--index',type=int,default=0)
        check(parser.parse_args())


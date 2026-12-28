"""Short local handoff probes, one unmodified learned model from a measured state.
--plan [--name night-generalist-handoff-...] [--anchors file.json] [--dev-only]
--check [--name ...]
An anchors file lists {checkpoint, sha256, module, files} records.
module defaults to generalist_pose, files is an optional dictionary of dependency hashes.
Model(path,prefix=4) must implement the V4 causal input and trace interface.
"""
from pathlib import Path
import argparse, importlib, inspect, json, os, random, re, shutil, socket, subprocess, sys, time
import numpy as np
from generalist_demo_late_wire import PROJECT,TRACK,CAMS,emit,sha
from generalist_demo_late_handoff import STARTS,SOURCES,capsule,prepare
from night_generalist_render import PY,SCENE,envvars
from night_generalist_late import prime,serve,test_wire

CODE=PROJECT/'iteration'
ENTRY=CODE/'generalist_demo_late_handoff_isaac.py'
SOURCE=PROJECT/'out/recheck/night-generalist-late'
def folder_root(name):
    assert re.fullmatch(r'night-generalist-handoff(?:-[a-z0-9-]+)?',name)
    return PROJECT/'out/recheck'/name
def model_file(module):
    assert re.fullmatch(r'generalist_[a-z0-9_]+',module)
    return CODE/(module+'.py')
def load_model(module):
    path=model_file(module)
    file=importlib.import_module(module)
    assert Path(file.__file__).resolve()==path
    cls=file.Model
    inspect.signature(cls).bind(Path('unused'),prefix=4)
    return cls
def plan(root,anchors):
    import torch
    parents=json.loads((SOURCE/'plan.json').read_text())
    frozen=json.loads((SOURCE/'dispatch.json').read_text())
    assert sha(SOURCE/'plan.json')==frozen['plan_hash'] and len(parents)==8
    parents=parents[:2]
    if anchors is None:
        selection=[{k:a[k] for k in ('checkpoint','sha256','anchor_job')} for a in parents]
    else:
        selection=json.loads(Path(anchors).read_text())
        assert isinstance(selection,list) and 1<=len(selection)<=8
    files=dict(parents[0]['files'])
    checks=[Path(__file__).resolve(),ENTRY,CODE/'generalist_demo_late_handoff.py',
       CODE/'generalist_demo_late_handoff_audit.py',CODE/'generalist_demo_late_report.py']
    files.update({str(k.relative_to(PROJECT)):sha(k) for k in checks})
    specs=[]
    for option in selection:
        assert set(option)<=set(('module','checkpoint','sha256','files','anchor_job','variant'))
        module=option.get('module','generalist_pose')
        path=model_file(module)
        check=(PROJECT/option['checkpoint']).resolve()
        assert check.is_relative_to(PROJECT/'out/recheck') and sha(check)==option['sha256']
        info=torch.load(check,map_location='cpu',weights_only=True,mmap=True)['spec']
        assert info['history'] and info['use_prior'] and info['source']=='native16'
        if 'variant' in option:assert option['variant']==info['name']
        if module=='generalist_pose':assert info['schema']=='increments-local6'
        extra=option.get('files',{})
        for k,v in extra.items():
            assert (PROJECT/k).resolve().is_relative_to(PROJECT)
            if k in files:assert files[k]==v
        specs.append(dict(anchor_job=option.get('anchor_job'),variant=info['name'],module=module,
             base=parents[0]['base'],checkpoint=str(check.relative_to(PROJECT)),sha256=option['sha256'],
             rate=50,prefix=4,rng=parents[0]['rng'],
             files={**files,**extra,str(path.relative_to(PROJECT)):sha(path)}))
    return specs

def check(args):
    root=folder_root(args.name)
    write=args.plan
    assert __debug__ and PY.is_file()
    if write:
        assert not (root/'job.id').exists()
        anchors=plan(root,args.anchors)
        starts=STARTS[:2] if args.dev_only else STARTS
    else:
        assert args.anchors is None and not args.dev_only
        rows=json.loads((root/'plan.json').read_text())
        starts=list(dict.fromkeys((r['episode'],r['start'],r['probe'],r['steps']) for r in rows))
        assert all(s in STARTS for s in starts)
    for ep,t,probe,_ in starts:prepare(root,ep,t,probe,write)
    if write:
        rows=[]
        for anchor in anchors:
            for ep,t,probe,n in starts:
                dst=capsule(root,ep,t)
                inputs={str((dst/k).relative_to(PROJECT)):sha(dst/k) for k in ('history.npz','source.json','snapshot.hdf5','audit.npz')}
                rows.append(dict(kind='late',name=f"{ep}-{probe}-{anchor['variant']}-{anchor['sha256'][:7]}",
                    probe=probe,episode=ep,split=SOURCES[ep][0],start=t,steps=n,assisted=True,official=False,
                    inputs=inputs,**anchor))
        assert len({r['name'] for r in rows})==len(rows)
    seen={}
    for row in rows:
        for k,v in {**row['inputs'],**row['files'],row['checkpoint']:row['sha256']}.items():
            if k not in seen:
                seen[k]=sha(PROJECT/k)
                if k.endswith('.py'):compile((PROJECT/k).read_text(),k,'exec')
            assert seen[k]==v,k
    # Avoid loading the entire VLM runtime in a CPU plan. The frozen V4 implementation
    # is already exercised by 95326. New implementations also verify the call signature at launch.
    import ast
    for module in set(row['module'] for row in rows):
        tree=ast.parse(model_file(module).read_text())
        cls,=[k for k in tree.body if isinstance(k,ast.ClassDef) and k.name=='Model']
        if not cls.bases:
            init,=[k for k in cls.body if isinstance(k,ast.FunctionDef) and k.name=='__init__']
            assert 'prefix' in [k.arg for k in (*init.args.args,*init.args.kwonlyargs)]
            assert any(isinstance(k,ast.FunctionDef) and k.name=='__call__' for k in cls.body)
    test_wire()
    from generalist_demo_late_handoff_audit import stability
    # A measured loss under a continuously closed command must flag ambiguity.
    # The captured live test is used only for the metric self-test, never for policy inputs.
    with np.load(SOURCE/'95326/0/physical.npz',allow_pickle=False) as z:
        target=np.load(SOURCE/'input/541-1200/audit.npz',allow_pickle=False)['part']
        def cut(i):
            return {k:z[k][i:i+50+(k not in ('issued','normalized'))] for k in z.files}
        assert not stability(cut(30),target,'carry')['early_restoration_ambiguity']
        assert stability(cut(88),target,'carry')['early_restoration_ambiguity']
    if write:emit(root/'plan.json',rows)
    assert rows==json.loads((root/'plan.json').read_text())
    print('Preflight passed',root/'plan.json',[(r['name'],r['steps']) for r in rows],flush=True)
class Guard:
    def __init__(self,sock,root):self.sock=sock;self.root=root
    def recv_into(self,*args):return self.sock.recv_into(*args)
    def sendall(self,*args):
        from night_start import allowed
        assert allowed(self.root)
        self.sock.sendall(*args)
def worker():
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    from night_start import allowed
    from eval_galbot import ck,task
    from generalist_demo_late_handoff_audit import report
    ROOT=folder_root(os.environ["ECM_EXPERIMENT"])
    start=time.monotonic()
    assert __debug__ and allowed(ROOT) and allowed(ROOT.parent/'generalist') and os.environ['ECM_EXPERIMENT']==ROOT.name
    job,index=os.environ['SLURM_ARRAY_JOB_ID'],os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and index.isdigit() and (ROOT/'job.id').read_text().strip()==job
    spec=json.loads((ROOT/'plan.json').read_text())[int(index)]
    assert spec['kind']=='late' and spec['probe'] in ('carry','closure') and spec['assisted'] and not spec['official']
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
    summary.update(wall_seconds=time.monotonic()-start,prompt=task,anchor_job=spec['anchor_job'])
    emit(folder/'summary.json',summary)
    print((folder/'summary.json').read_text(),flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:worker()
    else:
        parser=argparse.ArgumentParser()
        mode=parser.add_mutually_exclusive_group(required=True)
        mode.add_argument('--plan',action='store_true')
        mode.add_argument('--check',action='store_true')
        parser.add_argument('--name',default='night-generalist-handoff')
        parser.add_argument('--anchors',type=Path)
        parser.add_argument('--dev-only',action='store_true')
        check(parser.parse_args())


"""Repeat 95326 matched pickup probes with V4-compatible weights or a new source-pinned Model.

Example
python iteration/night_generalist_pickup.py --plan --name night-generalist-handoff-pickup-v5 \
    --dev-only --checkpoints first.pt second.pt
python iteration/night_generalist_pickup.py --check --name night-generalist-handoff-pickup-v5

The alternate --anchors JSON format is the same as night_generalist_handoff.
"""
from pathlib import Path
import argparse,ast,json,os,random,shutil,socket,subprocess,sys,time
import numpy as np
from night_generalist_handoff import (PROJECT,TRACK,CODE,PY,SCENE,ENTRY,SOURCE,Guard,load_model,
    plan,prime,serve,envvars,test_wire,folder_root,sha,emit,model_file)
NAMES=('night-generalist-handoff-pickup','night-generalist-handoff-pickup-')
def inputs(root,ep,t,original,write):
    key=f'{ep:03d}-{t}'
    src=SOURCE/'input'/key;dst=root/'input'/key
    assert original['episode']==ep and original['start']==t and original['assisted'] and not original['official']
    for path,digest in original['inputs'].items():assert sha(PROJECT/path)==digest
    if write:dst.mkdir(parents=True,exist_ok=True)
    for name in ('snapshot.hdf5','history.npz'):
        if write:shutil.copyfile(src/name,dst/name)
        assert sha(src/name)==sha(dst/name)
    # Original raw gripper_pos described two right fingers. This audit field alone
    # is corrected to match current public gripper_pos from actual driven joints.
    # Snapshot, all actor history and the simulator's live sensors are unchanged.
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_NAMES
    ids=[JOINT_NAMES.index(k+'_gripper_joint') for k in ('left','right')]
    assert ids==[65,69]
    with h5py.File(src/'snapshot.hdf5','r') as h:
        assert set(h['data/demo_0'])=={'initial_state'}
        actual=h['data/demo_0/initial_state/articulation/robot/joint_position'][0,ids]
    with np.load(src/'audit.npz',allow_pickle=False) as h:ref=dict(h)
    ref['grip']=actual
    if write:np.savez(dst/'audit.npz',**ref)
    with np.load(dst/'audit.npz',allow_pickle=False) as h:
        assert set(h.files)==set(ref)
        for k,v in ref.items():assert np.array_equal(h[k],v)
    s=json.loads((src/'source.json').read_text())
    s.update(baseline_job=95326,driven_joint_indices=ids,reference_only_change='grip')
    s['files']['audit.npz']=sha(dst/'audit.npz')
    if write:emit(dst/'source.json',s)
    assert json.loads((dst/'source.json').read_text())==s
    return {str((dst/f).relative_to(PROJECT)):sha(dst/f) for f in ('history.npz','source.json','snapshot.hdf5','audit.npz')}
def check(args):
    root=folder_root(args.name)
    assert root.name==NAMES[0] or root.name.startswith(NAMES[1])
    assert __debug__ and PY.is_file() and (SOURCE/'job.id').read_text().strip()=='95326'
    assert sha(SOURCE/'plan.json')==json.loads((SOURCE/'dispatch.json').read_text())['plan_hash']
    parents=json.loads((SOURCE/'plan.json').read_text())
    if args.plan:
        assert not (root/'job.id').exists()
        root.mkdir(exist_ok=True,parents=True)
        if args.checkpoints:
            selections=[]
            for path in args.checkpoints:
                ck=path.resolve()
                assert ck.is_relative_to(PROJECT/'out/recheck') and ck.is_file()
                selections.append(dict(module=args.module,checkpoint=str(ck.relative_to(PROJECT)),sha256=sha(ck)))
            args.anchors=root/'anchors.json';emit(args.anchors,selections)
        anchors=plan(root,args.anchors)
        extras={str(p.relative_to(PROJECT)):sha(p) for p in (CODE/'night_generalist_handoff.py',Path(__file__).resolve())}
        rows=[]
        for j in range(0,4 if args.dev_only else len(parents),2):
            p=parents[j]
            keys=inputs(root,p['episode'],p['start'],p,True)
            for anchor in anchors:
                a=dict(anchor,files={**anchor['files'],**extras})
                assert a['rate']==p['rate'] and a['prefix']==p['prefix'] and a['rng']==p['rng']
                rows.append(dict(kind='late',name=f"{p['episode']}-{p['probe']}-{a['variant']}-{a['sha256'][:7]}",
                    probe=p['probe'],episode=p['episode'],split=p['split'],start=p['start'],steps=p['steps'],
                    baseline_index=j,assisted=True,official=False,inputs=keys,**a))
    else:
        assert not args.anchors and not args.checkpoints and not args.dev_only
        rows=json.loads((root/'plan.json').read_text())
    assert 1<=len(rows)<=32 and len({r['name'] for r in rows})==len(rows)
    seen={}
    for r in rows:
        p=parents[r['baseline_index']]
        assert r['inputs']==inputs(root,r['episode'],r['start'],p,False)
        for k in ('split','episode','probe','start','steps','rate','prefix','rng'):assert p[k]==r[k]
        for k,v in {**r['inputs'],**r['files'],r['checkpoint']:r['sha256']}.items():
            if k not in seen:
                seen[k]=sha(PROJECT/k)
                if k.endswith('.py'):compile((PROJECT/k).read_text(),k,'exec')
            assert seen[k]==v,k
        tree=ast.parse(model_file(r['module']).read_text())
        assert any(isinstance(k,ast.ClassDef) and k.name=='Model' for k in tree.body)
    test_wire()
    if args.plan:emit(root/'plan.json',rows)
    assert rows==json.loads((root/'plan.json').read_text())
    print('Matched 95326 inputs, exact historical feedback and unmodified state snapshots',root,flush=True)
    print([(r['name'],r['steps']) for r in rows],flush=True)

def worker():
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    from night_start import allowed
    from eval_galbot import ck,task
    from generalist_demo_late_audit import report
    ROOT=folder_root(os.environ["ECM_EXPERIMENT"])
    start=time.monotonic()
    assert __debug__ and allowed(ROOT) and allowed(ROOT.parent/'generalist') and os.environ['ECM_EXPERIMENT']==ROOT.name
    job,index=os.environ['SLURM_ARRAY_JOB_ID'],os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and index.isdigit() and (ROOT/'job.id').read_text().strip()==job
    spec=json.loads((ROOT/'plan.json').read_text())[int(index)]
    assert spec['kind']=='late' and spec['probe'] in ('sponge','replacement') and spec['assisted'] and not spec['official']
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
    with np.load(dst/'audit.npz',allow_pickle=False) as ref:
        assert np.array_equal(ref['part'],np.asarray(summary['physical']['replacement_target_xyz']))
    summary.update(controller='single GR00T after restoration',model_module=spec['module'],
        input_baseline_job=95326,baseline_index=spec['baseline_index'],wall_seconds=time.monotonic()-start,prompt=task,anchor_job=spec['anchor_job'])
    emit(folder/'summary.json',summary)
    print((folder/'summary.json').read_text(),flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:worker()
    else:
        parser=argparse.ArgumentParser()
        mode=parser.add_mutually_exclusive_group(required=True)
        mode.add_argument('--plan',action='store_true')
        mode.add_argument('--check',action='store_true')
        parser.add_argument('--name',required=True)
        selection=parser.add_mutually_exclusive_group()
        selection.add_argument('--anchors',type=Path)
        selection.add_argument('--checkpoints',type=Path,nargs='+')
        parser.add_argument('--module',default='generalist_pose')
        parser.add_argument('--dev-only',action='store_true')
        check(parser.parse_args())


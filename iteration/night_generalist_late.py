"""Local physical probe only. Use --plan, --check, or scheduled worker via night_start."""
import os, sys, random, socket, shutil, time, subprocess, json, threading
from pathlib import Path
import numpy as np
from generalist_demo_late_wire import PROJECT,TRACK,ROOT,CAMS,emit,sha,receive,send,observation
from night_generalist_render import PY,SCENE,envvars
CODE=PROJECT/'iteration'
ENTRY=CODE/'generalist_demo_late_isaac.py'

def plan():
    from generalist_demo_late_prepare import STARTS, capsule, SOURCES
    checks=[Path(__file__).resolve(),CODE/'night_generalist_render.py',SCENE,
        *(CODE/('generalist_demo_late_'+k+'.py') for k in ('audit','isaac','wire','prepare')),
        *(TRACK/p for p in ('robofinals/applications/replay/entrypoints/replay_main_local.py',
        'robofinals/core/runtime/environment.py','robofinals/distributed/chamber_schema.py',
        'robofinals/distributed/grpc_policy.py','robofinals/core/mdp/actions/galbot_base_velocity_action.py',
        'robofinals/utils/object_utils.py','robofinals_tasks/chamber_service_task.py'))]
    files={str(p.relative_to(PROJECT)):sha(p) for p in checks}
    anchors=[]
    for name,exp,job in [('prior-2519','pair',95057),('measured-2519','measured',95097)]:
        folder=ROOT.parent/('night-generalist-v4-'+exp)
        assert int((folder/'job.id').read_text())==job
        source=json.loads((folder/'plan.json').read_text())[0]['cases'][0]
        assert source['variant']==name and source['prefix']==4 and source['rate']==50
        anchors.append(dict(anchor_job=job,**{k:source[k] for k in ('variant','base','checkpoint','sha256','rng','rate','prefix')},
            files={**source['files'],**files}))
    rows=[]
    for ep,t,task,n in STARTS:
        dst=capsule(ep,t)
        inputs={str((dst/k).relative_to(PROJECT)):sha(dst/k) for k in ('history.npz','source.json','snapshot.hdf5','audit.npz')}
        for a in anchors:
            rows.append(dict(kind='late',name=f"{ep}-{task}-{a['variant']}",split=SOURCES[ep][0],
               episode=ep,start=t,probe=task,steps=n,inputs=inputs,assisted=True,official=False,**a))
    return rows
def test_wire():
    # CPU-only schema round trip, plus a rejected non-public field.
    a,b=socket.socketpair()
    a.settimeout(15);b.settimeout(15)
    data={k:np.ones(s,dtype='u1') for k,s in CAMS.items()}
    data.update(joint_pos=np.arange(77,dtype='f'),actions=np.arange(19,dtype='f'))
    with a,b:
        tx=threading.Thread(target=send,args=(a,),kwargs=data)
        tx.start();r=observation(receive(b));tx.join()
        for k,v in data.items():assert np.array_equal(v,r[k])
    try:observation(dict(data,phase=0))
    except AssertionError:pass
    else:raise ValueError('Observation whitelist failed')
def check(write):
    import torch
    from generalist_demo_late_prepare import STARTS,prepare
    from generalist_demo_late_audit import span
    assert __debug__ and PY.is_file()
    if write:assert not (ROOT/'job.id').exists()
    for ep,t,_,_ in STARTS:prepare(ep,t,write)
    rows=plan()
    assert len(rows)==8 and len({x['name'] for x in rows})==8
    seen={}
    for row in rows:
        for k,v in {**row['inputs'],**row['files'],row['checkpoint']:row['sha256']}.items():
            if k not in seen:seen[k]=sha(PROJECT/k)
            assert v==seen[k],k
            if k.endswith('.py'):compile((PROJECT/k).read_text(),k,'exec')
    for row in rows[:2]:
        spec=torch.load(row['checkpoint'],map_location='cpu',weights_only=True,mmap=True)['spec']
        assert spec['schema']=='increments-local6' and spec['name']==row['variant']
        assert spec['prior_pos']==spec['prior_rot']==(row['anchor_job']==95057)
    test_wire()
    assert span(np.array([False,True,False,True,True]))==dict(start=2,longest_ticks=2,end_ticks=2)
    if write:emit(ROOT/'plan.json',rows)
    assert rows==json.loads((ROOT/'plan.json').read_text())
    print('Preflight verified',ROOT/'plan.json',[(r['name'],r['steps']) for r in rows],flush=True)

def prime(policy,dst):
    import torch
    from generalist_data import measure,LAGS
    assert not policy.past and policy.prefix==4 and tuple(LAGS)==(4,12,32,64)
    with np.load(dst/'history.npz',allow_pickle=False) as h:
        assert set(h.files)=={'joints','base','prior'}
        assert h['joints'].shape==(16,77) and h['base'].shape==(16,3) and h['prior'].shape==(19,)
        causal=measure(torch.from_numpy(h['joints']),torch.from_numpy(h['base']))
        for obs in causal.split(1):policy.past.append(obs)
        return h['prior'].copy()
def serve(sock,folder,policy,prior,steps):
    from night_start import allowed
    from generalist_codec import accepted
    import torch
    chunks=[];rgb=[];q=[]
    for t in range(0,steps,4):
        assert allowed(ROOT) and allowed(ROOT.parent/'generalist')
        public=observation(receive(sock))
        if t==0:
            # Reset clears the action manager. The sole missing prior is from observation t.
            public['actions']=prior.copy()
        else:
            assert np.max(abs(public['actions']-accepted(torch.from_numpy(chunks[-1][3])).numpy()))<1e-5
        q.append(public['joint_pos'].copy())
        rgb.append([public[k].copy() for k in CAMS])
        cmd=policy(public)
        assert cmd.shape==(16,20) and cmd.dtype==np.float32 and np.isfinite(cmd).all()
        chunks.append(cmd.copy())
        send(sock,outgoing=cmd[:4])
    done=receive(sock)
    assert set(done)=={'complete'} and int(done['complete'])==steps
    np.savez(folder/'trace.npz',q=q,prior=policy.priors,raw=policy.raws,code=policy.codes,context=policy.contexts,chunks=chunks)
    np.savez(folder/'rgb.npz',**{k:np.stack(v) for k,v in zip(CAMS,zip(*rgb))},ticks=np.arange(0,steps,4))
def worker():
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    from night_start import allowed
    from generalist_pose import Model
    from eval_galbot import ck,task
    from generalist_demo_late_audit import report
    start=time.monotonic()
    assert __debug__ and allowed(ROOT) and allowed(ROOT.parent/'generalist') and os.environ['ECM_EXPERIMENT']==ROOT.name
    job,index=os.environ['SLURM_ARRAY_JOB_ID'],os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and index.isdigit() and (ROOT/'job.id').read_text().strip()==job
    spec=json.loads((ROOT/'plan.json').read_text())[int(index)]
    assert spec['kind']=='late' and spec['assisted'] and not spec['official']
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
    policy=Model(Path(spec['checkpoint']),prefix=4)
    assert policy.expert.spec['name']==spec['variant']
    assert policy.expert.h.action_decoder.layer2.W[10,:,24:].count_nonzero()==0
    assert policy.expert.h.action_decoder.layer2.b[10,24:].count_nonzero()==0
    prior=prime(policy,dst)
    torch.manual_seed(spec['rng'])
    parent,child=socket.socketpair()
    with parent,child:
        parent.settimeout(300.)
        env=envvars();env['LATE_POLICY_FD']=str(child.fileno())
        proc=subprocess.Popen(args,env=env,cwd=TRACK,pass_fds=(child.fileno(),))
        child.close()
        try:
            serve(parent,folder,policy,prior,spec['steps'])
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
    if sys.argv[1:] in (['--plan'],['--check']):check(sys.argv[1]=='--plan')
    elif not sys.argv[1:]:worker()
    else:raise ValueError('Use --plan, --check, or a scheduled worker.')


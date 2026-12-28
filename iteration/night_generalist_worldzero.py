"""Paired diagnostic from each source's initial pose. No recorded actions, history, or future states in simulation."""
from pathlib import Path
import os,sys,json,shutil,random,socket,subprocess,time
import numpy as np
from night_generalist_handoff import (PROJECT,TRACK,CODE,PY,SCENE,Guard,load_model,
    plan,envvars,test_wire,folder_root,sha,emit)
from generalist_public_wire import observation
from generalist_demo_late_wire import send,receive,CAMS
ENTRY=CODE/'generalist_public_isaac.py'
SOURCES={67:('train','8cb6ae4b5e839ace6570ab34a68ec24757b6e1c213722340aa0e8bad36009809'),
         541:('dev','ec4babe3947c8dca925c42b19373e2bd99b643538b9ac4683e76662e6082211d')}
def prepare(root,ep):
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
    from generalist_data import manifest
    row,=[r for r in manifest() if int(r['episode'])==ep]
    split,digest=SOURCES[ep]
    src=PROJECT/f'out/recheck/generalist-{split}-original/{ep}/galbot_success.hdf5'
    assert sha(src)==digest and row['split']==split
    dst=root/'input'/f'{ep:03d}-0';dst.mkdir(exist_ok=True,parents=True)
    with h5py.File(src,'r') as f:
        d=f['data/demo_0'];s=d['initial_state'];o=d['obs']
        assert f.attrs['format_version']==1 and list(f['data'])==['demo_0']
        assert not np.any(o['actions'][0])
        q=s['articulation/robot/joint_position'][0]
        assert np.allclose(q-np.array(JOINT_DEFAULT_POS,np.float32),o['joint_pos'][0],rtol=0,atol=1.e-7)
        env=f['data'].attrs['env_args']
        cfg=json.loads(env)
        assert cfg['scene_backend']==cfg['task_backend']=='local'
        assert cfg['robot_name']=='Galbot-Mobile' and cfg['task_name']=='ChamberServiceTask'
        assert cfg['sim_args']['dt']*cfg['sim_args']['decimation']==.02
        state={}
        def add(k,v):
            if isinstance(v,h5py.Dataset):state[k]=v[()]
        s.visititems(add)
        assert len(state)==16 and all(x.shape[0]==1 and np.isfinite(x).all() for x in state.values())
        ref=dict(q=o['joint_pos'][0],v=o['joint_vel'][0],grip=q[[65,69]],eef=o['eef_pos'][0],quat=o['eef_quat'][0])
        with h5py.File(dst/'snapshot.tmp','w') as out:
            out.attrs['format_version']=1
            g=out.create_group('data');g.attrs['env_args']=env;g.attrs['total']=1
            demo=g.create_group('demo_0');demo.attrs['num_samples']=1
            a=demo.create_group('initial_state')
            for k,v in state.items():a.create_dataset(k,data=v)
        (dst/'snapshot.tmp').replace(dst/'snapshot.hdf5')
        np.savez(dst/'audit.npz',**ref)
    with h5py.File(dst/'snapshot.hdf5','r') as r:
        assert set(r['data/demo_0'])=={'initial_state'}
        for k,v in state.items():assert np.array_equal(r['data/demo_0/initial_state'][k][()],v)
    emit(dst/'source.json',dict(episode=ep,split=split,action_hash=row['action_hash'],source_sha256=digest,initial_state_only=True))
    return {str(p.relative_to(PROJECT)):sha(p) for p in [dst/'snapshot.hdf5',dst/'audit.npz',dst/'source.json']}

def panel(name,options,episodes=(67,541),steps=1200):
    root=folder_root(name);root.mkdir(exist_ok=True)
    assert not (root/'job.id').exists() and steps%4==0
    selection=[]
    for path,module in options:
        p=Path(path)
        train=p.parents[2]
        i=int(p.parent.name)
        row=json.loads((train/'plan.json').read_text())[i]
        assert json.loads((p.parent/'summary.json').read_text())['name']==row['name']
        selection.append(dict(module=module,checkpoint=path,sha256=sha(p),files=row['files'],anchor_job=p.parents[1].name))
    emit(root/'anchors.json',selection)
    anchors=plan(root,root/'anchors.json')
    extras={str(p.relative_to(PROJECT)):sha(p) for p in (Path(__file__).resolve(),ENTRY,CODE/'generalist_public_wire.py',CODE/'night_generalist_late.py')}
    packets={ep:prepare(root,ep) for ep in episodes}
    rows=[]
    for a in anchors:
        a=dict(a,files={**a['files'],**extras})
        for ep in episodes:
            rows.append(dict(kind='reset-check',name=f"start-{ep}-{a['variant']}",episode=ep,split=SOURCES[ep][0],start=0,
                        steps=steps,reset_only=True,official=False,inputs=packets[ep],**a))
    seen={}
    for s in rows:
        for k,v in {**s['inputs'],**s['files'],s['checkpoint']:s['sha256']}.items():
            if k not in seen:seen[k]=sha(PROJECT/k)
            assert v==seen[k],k
    test_wire()
    emit(root/'plan.json',rows)
    print('Verified',len(seen),'inputs',[(r['name'],r['steps']) for r in rows])

def serve(sock,folder,policy,steps):
    from night_start import allowed
    from generalist_codec import accepted
    import torch
    chunks=[];rgb=[];q=[]
    for t in range(0,steps,4):
        assert allowed(sock.root) and allowed(sock.root.parent/'generalist')
        public=observation(receive(sock))
        if t==0:
            assert np.count_nonzero(public['actions'])==0 and not policy.past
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
    np.savez(folder/'trace.npz',q=q,prior=policy.priors,raw=policy.raws,code=policy.codes,context=policy.contexts,chunks=chunks,odometry=policy.world)
    np.savez(folder/'rgb.npz',**{k:np.stack(v) for k,v in zip(CAMS,zip(*rgb))},ticks=np.arange(0,steps,4))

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
    assert spec['kind']=='reset-check' and spec['start']==0 and spec['reset_only'] and not spec['official']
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
    print('Full generalist from original initial state only',spec['name'],task,flush=True)
    Model=load_model(spec['module'])
    torch.backends.cuda.matmul.allow_tf32=False
    policy=Model(Path(spec['checkpoint']),prefix=4)
    assert policy.expert.spec['name']==spec['variant']
    assert policy.expert.h.action_decoder.layer2.W[10,:,24:].count_nonzero()==0
    assert policy.expert.h.action_decoder.layer2.b[10,24:].count_nonzero()==0
    assert not policy.past
    torch.manual_seed(spec['rng'])
    parent,child=socket.socketpair()
    with parent,child:
        parent.settimeout(400.)
        env=envvars();env['LATE_POLICY_FD']=str(child.fileno())
        proc=subprocess.Popen(args,env=env,cwd=TRACK,pass_fds=(child.fileno(),))
        child.close()
        try:
            serve(Guard(parent,ROOT),folder,policy,spec['steps'])
            assert proc.wait(timeout=90)==0
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=18)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()

    from generalist_codec import decode
    with np.load(folder/'physical.npz',allow_pickle=False) as f,np.load(folder/'trace.npz',allow_pickle=False) as t:
        assert len(t['q'])*4==len(f['issued'])==spec['steps'] and not t['prior'][0].any()
        assert np.array_equal(t['chunks'][:,:4].reshape(-1,20),f['issued'])
        assert np.array_equal(t['q'],f['joint_pos'][:-1:4])
        assert np.array_equal(t['prior'],f['actions'][:-1:4])
        from generalist_odopublic_codec import sequence
        q,p,r=[torch.from_numpy(f[j]) for j in ('joint_pos','eef_pos','eef_quat')]
        odo=sequence(q,p,r,torch.arange(0,spec['steps'],4))[0]
        odo_error=float(abs(odo.numpy()-t['odometry']).max())
        assert odo_error<1.e-5
        err=float(abs(decode(torch.from_numpy(t['code'])).numpy()-t['chunks']).max())
        assert err<1.e-5
        poses={k:float(abs(f[k]-f[k][0]).max()) for k in f if k.endswith('/joint_position') and 'robot' not in k}
    paths=['trace.npz','physical.npz','rgb.npz','readback.json']
    result=dict(study='reset-parity',name=spec['name'],episode=spec['episode'],steps=spec['steps'],rate=spec['rate'],
          prefix=4,official=False,initial_state_only=True,expert_steps_issued=0,post_start_restorations=0,
          checkpoint_sha256=spec['sha256'],max_sensor_difference=odo_error,public_prior_match=True,policy_decoding_error=err,max_joint_changes=poses,
          hashes={k:sha(folder/k) for k in paths},seconds=time.monotonic()-start)
    emit(folder/'summary.json',result)
    print('PASS',result,flush=True)
if __name__=='__main__':worker()

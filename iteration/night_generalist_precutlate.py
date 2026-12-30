"""Late assisted probes matched to the two 96217 physical starts.

The simulator resets once from the identical pose capsule. Policy histories
contain causal public measurements, including world-frame tool sensors. The
880-step replacement probe overlaps the earlier 780-step baseline only for
its first 780 commands. No score or successful completion is inferred.
"""
from pathlib import Path
import os,sys,json,shutil,random,socket,subprocess,time
import numpy as np
from night_generalist_handoff import (PROJECT,TRACK,CODE,PY,SCENE,Guard,load_model,
    plan,envvars,test_wire,folder_root,sha,emit)
from night_generalist_precut import (prime,histories,error,serve,displacement,ENTRY,SOURCES)
POINTS=((541,1200),(541,4048))
NAME='night-generalist-handoff-precutlate'
OPTIONS=[('out/recheck/night-generalist-public/96155/0/epoch-1-shard-12.pt','generalist_public'),
         ('out/recheck/night-generalist-route/96178/0/epoch-1-shard-12.pt','generalist_route')]
MODELS={k for _,k in OPTIONS}
BASELINE=folder_root('night-generalist-handoff-pickup-v13-measured')
HASH='894e3614dc5e0ded556be5e675419dfd12f3cb6c35457d6aab460bed3619dace'
EARLY='a229779e999b389bb0fd522615cb1bca99f9e196140a0b3c959d5cf49abeff53'
PROBES={1200:('sponge',880,0),4048:('replacement',780,2)}
def prepare(root,ep,t):
    from collections import deque
    from types import SimpleNamespace
    import torch
    from generalist_codec import accepted
    from generalist_data import manifest,history
    from generalist_odopublic_codec import sequence
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS,JOINT_NAMES
    assert (ep,t) in POINTS and t>64 and t%4==0
    assert (BASELINE/'job.id').read_text().strip()=='96217' and sha(BASELINE/'plan.json')==HASH
    probe,old_steps,i=PROBES[t]
    old=json.loads((BASELINE/'plan.json').read_text())[i]
    assert old['probe']==probe and old['start']==t and old['episode']==ep and old['steps']==old_steps
    assert all(sha(PROJECT/k)==v for k,v in old['inputs'].items())
    baseline=BASELINE/'input'/f'{ep:03d}-{t}'
    prior_source=json.loads((baseline/'source.json').read_text())
    assert prior_source['state']==t-1 and prior_source['prior_observations']==list(range(t-64,t,4))
    row,=[r for r in manifest() if int(r['episode'])==ep]
    split,digest=SOURCES[ep]
    src=PROJECT/f'out/recheck/generalist-{split}-original/{ep}/galbot_success.hdf5'
    assert sha(src)==digest and row['split']==split=='dev' and row['action_hash']==prior_source['manifest_hash']
    dst=root/'input'/f'{ep:03d}-{t}';dst.mkdir(exist_ok=True,parents=True)
    with h5py.File(src,'r') as f:
        d=f['data/demo_0'];s=d['states'];o=d['obs']
        assert f.attrs['format_version']==1 and list(f['data'])==['demo_0']
        env=f['data'].attrs['env_args'];cfg=json.loads(env)
        assert cfg['scene_backend']==cfg['task_backend']=='local'
        assert cfg['robot_name']=='Galbot-Mobile' and cfg['task_name']=='ChamberServiceTask'
        assert cfg['sim_args']['dt']*cfg['sim_args']['decimation']==.02
        assert cfg['scene_name'].endswith('/scene04_1.usd') and cfg['seed']==0
        state={}
        def add(k,v):
            if isinstance(v,h5py.Dataset):state[k]=v[t-1:t]
        s.visititems(add)
        assert len(state)==16 and all(x.shape[0]==1 and x.dtype==np.float32 and np.isfinite(x).all() for x in state.values())
        assert -state['articulation/Chamber001_01/joint_position'][0,0]>.6
        q,p,r,past=[o[k][t-64:t+1] for k in ('joint_pos','eef_pos','eef_quat','actions')]
        assert np.array_equal(past,d['actions'][t-65:t])
        assert np.array_equal(s['articulation/robot/joint_position'][t-65:t]-np.array(JOINT_DEFAULT_POS,np.float32),q)
        assert np.array_equal(state['articulation/robot/joint_velocity'][0],o['joint_vel'][t])
        ids=[JOINT_NAMES.index(k+'_gripper_joint') for k in ('left','right')]
        assert ids==[65,69]
        grip=state['articulation/robot/joint_position'][0,ids]
        assert abs(grip).max()<.01 and (past[-1,14:16]>0).all()
        ref=dict(q=q[-1],v=o['joint_vel'][t],grip=grip,eef=p[-1],quat=r[-1])
        feedback=accepted(torch.from_numpy(past)).numpy()
        # No recorded command at t or later. Only lagged measurements,
        # preceding accepted base velocities and the single prior at t-1.
        hist=dict(joints=q[:-1:4],base=feedback[:-1:4,16:],eef=p[:-1:4],quat=r[:-1:4],prior=feedback[-1])
        with np.load(baseline/'history.npz',allow_pickle=False) as h:
            assert set(h.files)=={'joints','base','prior'}
            for k in h.files:assert np.array_equal(h[k],hist[k])
        with np.load(baseline/'audit.npz',allow_pickle=False) as a:
            for k in ref:assert np.array_equal(a[k],ref[k])
        shutil.copyfile(baseline/'snapshot.hdf5',dst/'snapshot.hdf5')
        assert sha(dst/'snapshot.hdf5')==sha(baseline/'snapshot.hdf5')
        np.savez(dst/'audit.npz',**ref)
        np.savez(dst/'history.npz',**hist)
    with h5py.File(dst/'snapshot.hdf5','r') as f:
        assert set(f['data/demo_0'])=={'initial_state'}
        for k,v in state.items():assert np.array_equal(f['data/demo_0/initial_state'][k][()],v)
    for filename,data in [('audit',ref),('history',hist)]:
        with np.load(dst/(filename+'.npz'),allow_pickle=False) as h:
            assert set(h.files)==set(data)
            for k,v in data.items():assert np.array_equal(h[k],v)
    # Independently compare full 50 Hz history and 4-step query indexing.
    c,w=histories(dst,q[-1:],p[-1:],r[-1:],feedback[-1:])
    exact=history(torch.from_numpy(np.vstack((q[0],q))),torch.from_numpy(past),torch.tensor([65]))
    world=sequence(torch.from_numpy(q),torch.from_numpy(p),torch.from_numpy(r),torch.tensor([64]))[0]
    local_gap=error(c,exact.numpy());world_gap=error(w,world.numpy())
    for use_world in (False,True):
        carrier=SimpleNamespace(prefix=4,past=deque(maxlen=17))
        if use_world:carrier.global_readings=deque(maxlen=17)
        prior=prime(carrier,dst)
        assert np.array_equal(prior,feedback[-1])
        from generalist_data import measure,context,LAGS
        from generalist_odopublic_codec import reading,history as world_history
        carrier.past.append(measure(torch.from_numpy(q[-1:]),torch.from_numpy(prior[None,16:])))
        def stack(buf):return torch.stack([buf[-1-i//4] for i in (0,)+LAGS],1)
        error(context(stack(carrier.past)).numpy(),c)
        if use_world:
            carrier.global_readings.append(reading(*[torch.from_numpy(v[-1:])for v in (q,p,r)]))
            error(world_history(stack(carrier.global_readings)).numpy(),w)
    emit(dst/'source.json',dict(episode=ep,split=split,action_hash=row['action_hash'],source_sha256=digest,
          matched_job=96217,baseline_steps=old_steps,matched_snapshot_sha256=sha(baseline/'snapshot.hdf5'),
          observation=t,state=t-1,last_accepted=t-1,prior_observations=list(range(t-64,t,4)),
          max_context_difference=local_gap,max_sensor_difference=world_gap,assisted=True,official=False))
    print('Verified late probe',ep,t,'context',local_gap,'odometry',world_gap,flush=True)
    return {str(p.relative_to(PROJECT)):sha(p) for p in [dst/'snapshot.hdf5',dst/'history.npz',dst/'audit.npz',dst/'source.json']}

def panel(name=NAME,options=OPTIONS,points=POINTS,steps=880):
    import torch
    torch.set_num_threads(1)
    assert (name,options,points,steps)==(NAME,OPTIONS,POINTS,880)
    assert sha(CODE/'night_generalist_precut.py')==EARLY
    assert __debug__ and PY.is_file() and steps>0 and steps%4==0
    assert points and len(set(points))==len(points) and all(pt in POINTS for pt in points)
    root=folder_root(name);root.mkdir(exist_ok=True)
    assert not (root/'job.id').exists() and not (root/'dispatch.json').exists()
    selection=[]
    for path,module in options:
        assert module in MODELS
        p=(PROJECT/Path(path)).resolve()
        assert p.is_relative_to(PROJECT/'out/recheck')
        train=p.parents[2];i=int(p.parent.name)
        row=json.loads((train/'plan.json').read_text())[i]
        assert json.loads((p.parent/'summary.json').read_text())['name']==row['name']
        assert row['frame'] in ('base','wrist') and row['schema']==row['frame']+'-local6'
        assert not row['prior_pos'] and not row['prior_rot']
        expect='generalist_route' if 'route_type' in row else 'generalist_public' if 'use_world' in row else 'generalist_spatial'
        assert module==expect
        model=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
        assert model['spec']==row and model['info']['episodes']==802 and model['info']['epochs_completed']==1
        selection.append(dict(module=module,checkpoint=str(p.relative_to(PROJECT)),sha256=sha(p),files=row['files'],anchor_job=p.parents[1].name))
    emit(root/'anchors.json',selection)
    anchors=plan(root,root/'anchors.json')
    extras={str(p.relative_to(PROJECT)):sha(p) for p in (Path(__file__).resolve(),ENTRY,CODE/'night_generalist_precut.py',CODE/'generalist_public_wire.py',
            CODE/'night_generalist_late.py',CODE/'generalist_odopublic_codec.py',CODE/'generalist_spatial_codec.py')}
    packets={(ep,t):prepare(root,ep,t) for ep,t in points}
    rows=[]
    for ep,t in points:
        probe,old_steps,i=PROBES[t]
        for a in anchors:
            a=dict(a,files={**a['files'],**extras})
            assert a['rng']==json.loads((BASELINE/'plan.json').read_text())[i]['rng']
            rows.append(dict(kind='late',name=f"late-{ep}-{probe}-{a['variant']}",episode=ep,split='dev',start=t,
                  probe=probe,steps=steps,baseline_steps=old_steps,baseline_index=i,matched_job=96217,
                  assisted=True,official=False,inputs=packets[ep,t],**a))
    seen={}
    for s in rows:
        for k,v in {**s['inputs'],**s['files'],s['checkpoint']:s['sha256']}.items():
            if k not in seen:seen[k]=sha(PROJECT/k)
            assert v==seen[k],k
    test_wire()
    emit(root/'plan.json',rows)
    print('Verified',len(seen),'inputs',[(r['name'],r['steps']) for r in rows])

def verify(folder,dst,spec):
    import torch
    from generalist_codec import accepted,decode
    from generalist_demo_late_wire import normalize
    from generalist_spatial_codec import absolute
    n=spec['steps']
    check=json.loads((folder/'readback.json').read_text())
    assert check['passed'] and check['restorations']==1 and not check['actuator_and_contact_caches_restored']
    assert all(check['max_abs_error']['public/'+k]<2.e-4 for k in ('gripper_pos','eef_pos','eef_quat'))
    with np.load(folder/'physical.npz',allow_pickle=False) as f,np.load(folder/'trace.npz',allow_pickle=False) as t:
        assert len(t['q'])*4==len(f['issued'])==n and len(f['actions'])==n+1
        assert t['chunks'].shape==(n//4,16,20) and t['code'].shape==t['raw'].shape==(n//4,16,24)
        assert np.array_equal(t['chunks'][:,:4].reshape(-1,20),f['issued'])
        for key,name in [('q','joint_pos'),('p','eef_pos'),('r','eef_quat'),('raw_prior','actions')]:
            assert np.array_equal(t[key],f[name][:-1:4])
        assert np.array_equal(t['restored_prior'],f['actions'][0])
        assert np.array_equal(t['prior'][1:],t['raw_prior'][1:])
        context,body=histories(dst,t['q'],t['p'],t['r'],t['prior'])
        context_error=error(t['context'],context)
        assert ('odometry' in t)==(spec['module']!='generalist_spatial')
        world_error=error(t['odometry'],body) if 'odometry' in t else None
        normalized=error(np.stack([normalize(a) for a in f['issued']]),f['normalized'])
        command=error(accepted(torch.from_numpy(f['issued'])).numpy(),f['actions'][1:])
        model_spec=json.loads((Path(spec['checkpoint']).parents[2]/'plan.json').read_text())[int(Path(spec['checkpoint']).parent.name)]
        code=absolute(torch.from_numpy(t['raw']),torch.from_numpy(t['context']),torch.from_numpy(t['prior']),
                      False,False,model_spec['frame']=='wrist')
        raw_error=error(code.numpy(),t['code'])
        decoded=error(decode(torch.from_numpy(t['code'])).numpy(),t['chunks'])
        angles=-f['articulation/Chamber001_01/joint_position'][:,0]
        assert angles[0]>.6 and np.isfinite(angles).all()
        return dict(max_context_difference=context_error,max_sensor_difference=world_error,
           raw_restored_prior=t['restored_prior'],model_initial_prior=t['prior'][0],subsequent_priors_match=True,
           normalized_action_error=normalized,accepted_action_error=command,raw_to_code_error=raw_error,
           policy_decoding_error=decoded,first_tick=displacement(f),
           hinge_degrees=dict(initial=float(np.degrees(angles[0])),peak=float(np.degrees(angles.max())),end=float(np.degrees(angles[-1]))))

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
    assert spec['kind']=='late' and ROOT.name==NAME and spec['steps']==880 and spec['assisted'] and not spec['official']
    assert (spec['episode'],spec['start']) in POINTS and spec['module'] in MODELS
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
    print('Assisted late task diagnostic, no competition credit',spec['name'],task,flush=True)
    Model=load_model(spec['module'])
    torch.backends.cuda.matmul.allow_tf32=False
    policy=Model(Path(spec['checkpoint']),prefix=4)
    assert policy.expert.spec['name']==spec['variant']
    assert policy.expert.h.action_decoder.layer2.W[10,:,24:].count_nonzero()==0
    assert policy.expert.h.action_decoder.layer2.b[10,24:].count_nonzero()==0
    assert not policy.past and hasattr(policy,'global_readings')==(spec['module']!='generalist_spatial')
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

    metrics=verify(folder,dst,spec)
    paths=['trace.npz','physical.npz','rgb.npz','readback.json']
    result=dict(study='late',probe=spec['probe'],matched_job=96217,baseline_steps=spec['baseline_steps'],name=spec['name'],episode=spec['episode'],split=spec['split'],start=spec['start'],
          steps=spec['steps'],rate=spec['rate'],prefix=4,official=False,assisted=True,prior_observations=16,
          expert_steps_issued=0,post_start_restorations=0,checkpoint_sha256=spec['sha256'],
          hashes={k:sha(folder/k) for k in paths},seconds=time.monotonic()-start,**metrics)
    emit(folder/'summary.json',result)
    print('PASS',result,flush=True)
if __name__=='__main__':worker()

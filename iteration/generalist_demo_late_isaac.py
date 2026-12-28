"""One physical state restoration in an isolated local world. No trajectory replay or score input."""
from pathlib import Path
import os, json, socket, sys, time
import h5py, torch, numpy as np
from robofinals.applications.replay.entrypoints import replay_main_local as upstream
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generalist_demo_late_wire import ROOT,CAMS,send,receive,observation,normalize,emit

def read_state(path):
    with h5py.File(path,'r') as f:
        assert set(f['data/demo_0'])=={'initial_state'} and f.attrs['format_version']==1
        data={}
        def visit(key,node):
            if isinstance(node,h5py.Dataset):data[key]=node[()]
        f['data/demo_0/initial_state'].visititems(visit)
        assert len(data)==16
        return json.loads(f['data'].attrs['env_args']),data
def tensor_state(data):
    out={}
    for k,x in data.items():
        group,name,field=k.split('/')
        out.setdefault(group,{}).setdefault(name,{})[field]=torch.from_numpy(x.copy())
    return out
def array(t):
    return t.detach().cpu().numpy()[0].copy()
def scene(env):
    return {f'{k}/{name}/{key}':array(x) for k,objects in env.scene.get_state(is_relative=False).items()
            for name,fields in objects.items() for key,x in fields.items() if k in ('articulation','rigid_object')}
def residuals(data,readback,obs,ref):
    err={}
    for name,desired in data.items():
        got=readback[name].copy()
        if name.endswith('/root_pose') and np.dot(got[3:],desired[0,3:])<0:got[3:]*=-1
        assert got.shape==desired[0].shape and np.isfinite(got).all()
        err[name]=float(np.max(abs(got-desired[0])))
    for key,field in [('joint_pos','q'),('joint_vel','v'),('gripper_pos','grip'),('eef_pos','eef'),('eef_quat','quat')]:
        x=array(obs[key]);y=ref[field]
        if key=='eef_quat':x[(x*y).sum(-1)<0]*=-1
        assert x.shape==y.shape and np.isfinite(x).all()
        err['public/'+key]=float(np.max(abs(x-y)))
    return err
def restore(env,data,run,audit):
    assert env.num_envs==1 and abs(float(env.step_dt)-.02)<1e-8
    assert env.action_manager.total_action_dim==19 and 'base_velocity_action' in env.action_manager.active_terms
    env.reset_to(tensor_state(data),is_relative=False)
    env.sim.forward()
    env.sim.render()
    for sensor in env.scene.sensors.values():sensor.update(env.step_dt,force_recompute=True)
    obs=env.observation_manager.compute()['policy']
    got=scene(env)
    with np.load(audit,allow_pickle=False) as ref:
        err=residuals(data,got,obs,ref)
    # All positions, velocities and poses are checked before any action.
    # The frame-transform and finger checks are separate derived diagnostics.
    passed=all(x <= (2e-3 if k.endswith('velocity') or k=='public/joint_vel' else 2e-4)
        for k,x in err.items() if k not in ('public/gripper_pos','public/eef_pos','public/eef_quat'))
    report=dict(max_abs_error=err,passed=passed,restorations=1,rate=50,step_dt=float(env.step_dt),
       extra_sensor_refresh='sim.forward, render, sensor.update before first query only',
       contact_available='pairwise_contact__spongebody__chamber' in env.scene.sensors,
       actuator_and_contact_caches_restored=False)
    emit(run/'readback.json',report)
    print('One state restored',report,flush=True)
    assert passed,'Rejected snapshot before first query. See readback.json'
    return obs

def record(env,obs,enabled):
    from robofinals.utils.object_utils import check_declared_contact_sensor
    row=scene(env)
    for key in ('joint_pos','joint_vel','gripper_pos','eef_pos','eef_quat','actions'):
        row[key]=array(obs[key])
    row['pair_contact']=int(bool(check_declared_contact_sensor(env,('spongebody','chamber'))[0])) if enabled else -1
    return row
def public(obs):
    d=observation({key:array(obs[key]) for key in (*CAMS,'joint_pos','actions')})
    return d
def interact(env,app,obs,run,steps,sock):
    has_contact='pairwise_contact__spongebody__chamber' in env.scene.sensors
    rows=[record(env,obs,has_contact)];cmd=[];applied=[];start=time.monotonic()
    assert steps%4==0 and all(np.ptp(array(obs[k]))>16 for k in CAMS)
    for i in range(0,steps,4):
        assert app.is_running() and not (ROOT/'STOP').exists()
        send(sock,**public(obs))
        packet=receive(sock)
        assert set(packet)=={'outgoing'} and packet['outgoing'].shape==(4,20)
        for a in packet['outgoing']:
            act=normalize(a)
            state,_,terminated,truncated,_=env.step(torch.from_numpy(act[None]))
            assert not bool(terminated[0]) and not bool(truncated[0]),'Unexpected terminal boundary'
            obs=state['policy']
            rows.append(record(env,obs,has_contact))
            cmd.append(a.copy());applied.append(act.copy())
        if (i+4)%100==0:
            print('Live policy steps',i+4,'elapsed',round(time.monotonic()-start,2),flush=True)
    assert len(rows)==steps+1 and len(cmd)==steps
    np.savez(run/'physical.npz',issued=cmd,normalized=applied,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    send(sock,complete=np.int32(steps))
def run():
    assert __debug__ and os.environ['ECM_EXPERIMENT']==ROOT.name
    job,index=os.environ['SLURM_ARRAY_JOB_ID'],os.environ['SLURM_ARRAY_TASK_ID']
    assert job.isdigit() and index.isdigit() and (ROOT/'job.id').read_text().strip()==job
    spec=json.loads((ROOT/'plan.json').read_text())[int(index)]
    folder=ROOT/job/index
    args=upstream._build_parser().parse_args()
    assert args.replay_mode=='action' and args.device=='cpu' and args.record and args.headless and args.enable_full_local_scene
    assert Path(args.layout)==folder/'scene/scene04_1.usd'
    dst=ROOT/'input'/f"{spec['episode']:03d}-{spec['start']}"
    assert Path(args.dataset_file)==dst/'snapshot.hdf5'
    assert CAMS=={k:s for k,d,s in OBSERVATION_SCHEMA if k.endswith('_rgb') and d=='uint8'}
    params,data=read_state(args.dataset_file)
    assert params['task_name']=='ChamberServiceTask' and params['robot_name']=='Galbot-Mobile'
    assert params['scene_backend']==params['task_backend']=='local'
    sock=socket.socket(fileno=int(os.environ.pop('LATE_POLICY_FD')))
    sock.settimeout(240.)
    launcher=upstream.AppLauncher(args)
    app=launcher.app
    env=None
    try:
        from robofinals.utils.env import discover_and_import_robofinals_modules
        discover_and_import_robofinals_modules()
        from robofinals.core.compat import CompatibilityLayer
        CompatibilityLayer(backend=getattr(args,'physics_backend',None)).enable()
        from robofinals.utils.place_utils.env_utils import reset_physx
        # The upstream local action environment initializes assets and native physics only.
        # The data file contains one initial state and no actions, observations or future states.
        env=upstream._build_local_env(args,launcher,params,params['task_name'],params['robot_name'],
                 args.layout,'demo_0',scene_backend='local',task_backend='local')
        reset_physx(env)
        env.reset(seed=env.cfg.seed)
        from pxr import UsdGeom
        floor=env.sim.stage.GetPrimAtPath('/World/envs/env_0/Scene/FlatGrid/Environment/Geometry')
        if floor.IsValid():UsdGeom.Imageable(floor).MakeInvisible()
        obs=restore(env,data,folder,dst/'audit.npz')
        interact(env,app,obs,folder,spec['steps'],sock)
    finally:
        sock.close()
        if env is not None:env.close()
        app.close()
if __name__=='__main__':run()


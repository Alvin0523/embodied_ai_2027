import torch,numpy as np,time
from generalist_demo_late_isaac import record
"""Same simulation as the first reset check with two more official EEF fields."""
from generalist_demo_late_isaac import array
from generalist_public_wire import observation
from generalist_demo_late_wire import ROOT,CAMS,send,receive,normalize,emit
def public(obs):
    d=observation({key:array(obs[key]) for key in (*CAMS,'joint_pos','actions','eef_pos','eef_quat')})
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

"""Short probes with strict pose, finger and sensor readback before first prediction."""
from pathlib import Path
import os,sys,socket,json,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generalist_demo_late_isaac import upstream,read_state,restore,OBSERVATION_SCHEMA,CAMS
from generalist_demo_late_wire import PROJECT


def isolated_env(args,launcher,params,folder):
    from robofinals.core.runtime.isaac import lifecycle_env_from_config
    mode=upstream.ExecuteMode.REPLAY_ACTION
    task=params['task_name'];robot=params['robot_name']
    cfg=upstream.parse_env_cfg(
        enable_full_local_scene=args.enable_full_local_scene,scene_backend='local',task_backend='local',
        task_name=task,robot_name=robot,scene_name=args.layout,robot_scale=1.0,
        device=args.device,num_envs=1,use_fabric=True,
        replay_cfgs=dict(hdf5_path=args.dataset_file,ep_meta=params,ep_names=['demo_0'],
                         add_camera_to_observation=bool(launcher._enable_cameras and args.record)),
        first_person_view=args.first_person_view,enable_cameras=launcher._enable_cameras,execute_mode=mode,
        usd_simplify=params.get('usd_simplify',False),seed=params.get('seed'),
        sources=params.get('sources',params.get('source')),object_projects=params.get('object_projects'),
        headless_mode=args.headless)
    cfg.env_name=f"ReplayMainLocal-{task}-{robot}-v0"
    cfg.terminations.time_out=None
    # Same local environment settings as replay_main_local._build_local_env,
    # except for the path used by the recorder. Do not share a node-wide HDF5 file.
    output=folder/'recorder'
    output.mkdir(mode=0o700)
    old=str(cfg.recorders.dataset_export_dir_path)
    cfg.recorders.dataset_export_dir_path=str(output.resolve())
    assert Path(cfg.recorders.dataset_export_dir_path)==output.resolve()
    print('Private Isaac recorder',old,'to',cfg.recorders.dataset_export_dir_path,flush=True)
    return lifecycle_env_from_config(cfg,env_name=cfg.env_name,application='replay',
         task_name=task,robot_name=robot,scene_name=args.layout,execute_mode=mode.name)

def run():
    name=os.environ['ECM_EXPERIMENT']
    assert __debug__ and re.fullmatch(r'night-generalist-handoff(?:-[a-z0-9-]+)?',name)
    ROOT=PROJECT/'out/recheck'/name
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
        env=isolated_env(args,launcher,params,folder)
        reset_physx(env)
        env.reset(seed=env.cfg.seed)
        from pxr import UsdGeom
        floor=env.sim.stage.GetPrimAtPath('/World/envs/env_0/Scene/FlatGrid/Environment/Geometry')
        if floor.IsValid():UsdGeom.Imageable(floor).MakeInvisible()
        obs=restore(env,data,folder,dst/'audit.npz')
        # This experiment additionally requires derived poses and both driven
        # finger positions to match, before the first policy observation.
        check=json.loads((folder/'readback.json').read_text())
        for field in ('gripper_pos','eef_pos','eef_quat'):
            assert check['max_abs_error']['public/'+field]<2.e-4,field
        assert check['contact_available'] and not (ROOT/'STOP').exists()
        interact(env,app,obs,folder,spec['steps'],sock)
    except BaseException:
        import traceback
        failure=traceback.format_exc()
        print('Simulator child failed before shutdown',failure,flush=True)
        (folder/'child-error.txt').write_text(failure)
        raise
    finally:
        sock.close()
        if env is not None:env.close()
        app.close()
if __name__=='__main__':run()

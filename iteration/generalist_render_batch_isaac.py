"""Finite offline ReplayProfile.STATE capture. Must run in the simulator venv on an allocated worker."""
from pathlib import Path
import json,os,time
import h5py
import numpy as np
import torch
from robofinals.applications.replay.entrypoints import replay_main_local as upstream
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS,OBSERVATION_SCHEMA

PROJECT=Path(__file__).resolve().parents[1]
CAMERAS={k:s for k,dt,s in OBSERVATION_SCHEMA if k.endswith('_rgb') and dt=='uint8'}
ROOT=PROJECT/'out/recheck/generalist-render/v2'
SHARD=os.environ['SLURM_ARRAY_TASK_ID']
INPUT=ROOT/'input'/SHARD/'states.hdf5'
COUNT=1174
def numpy(t):
    return t.detach().cpu().numpy().copy()
def capture(env,episode,folder,app):
    from robofinals.applications.replay import ReplayApplication, ReplayProfile, Trajectory
    from robofinals.utils.teleop_utils import get_state_by_frame
    states=tuple(get_state_by_frame(episode,i) for i in range(COUNT))
    assert all(s is not None for s in states) and get_state_by_frame(episode,COUNT) is None
    assert set(episode.data)=={'states','initial_state'}
    assert all(s['articulation']['robot']['root_pose'].shape==(1,7) for s in states)
    start=time.perf_counter()
    class Observer:
        def __init__(self):
            self.index=-1
            self.rows=[]
        def on_session_start(self,*args):pass
        def on_session_close(self,*args):pass
        def on_transition(self,_context,_transition):
            i=self.index
            self.index+=1
            if i<0:return
            assert i<len(states) and app.is_running()
            if (ROOT/'STOP').exists() or (ROOT.parent/'STOP').exists() or (ROOT.parent.parent/'night-generalist-render-v2/STOP').exists():
                raise RuntimeError('Stop marker')
            # Same state refresh sequence as upstream _replay_state_episode. No step or action.
            env.sim.forward()
            env.sim.render()
            for sensor in env.scene.sensors.values():
                sensor.update(env.step_dt,force_recompute=True)
            policy=env.observation_manager.compute()['policy']
            observed=env.scene.get_state(is_relative=False)
            robot=observed['articulation']['robot']
            root=numpy(robot['root_pose'][0])
            q=numpy(robot['joint_position'][0])-np.asarray(JOINT_DEFAULT_POS,dtype=np.float32)
            q_public=numpy(policy['joint_pos'][0])
            assert q_public.shape==(77,) and root.shape==(7,)
            art_error=float(np.max(np.abs(q-q_public)))
            # Record only the residual for non-robot transforms. They are never training inputs.
            object_error=0.
            for group,assets in states[i].items():
                for name,fields in assets.items():
                    if name=='robot' or 'root_pose' not in fields:continue
                    expected=numpy(fields['root_pose'][0])
                    pose=numpy(observed[group][name]['root_pose'][0])
                    if np.dot(expected[3:],pose[3:])<0:pose[3:]*=-1
                    object_error=max(object_error,float(abs(expected-pose).max()))
            row=dict(root_xyzw=root,q=q_public,q_check=art_error,object_pose_check=object_error)
            for key,shape in CAMERAS.items():
                rgb=numpy(policy[key][0])
                assert rgb.shape==shape and rgb.dtype==np.uint8 and np.ptp(rgb)>16,(key,rgb.shape,rgb.dtype)
                row[key]=rgb
            row['elapsed_s']=time.perf_counter()-start
            self.rows.append(row)
            if (i+1)%128==0 or i==COUNT-1:
                print('Rendered',i+1,'states. Last readback',root,'elapsed_s',round(row['elapsed_s'],3),flush=True)
    obs=Observer()
    report=ReplayApplication(env.lifecycle,profile=ReplayProfile.STATE,observers=(obs,)).replay(
        'render-train-001',Trajectory(schema_version=1,initial_state=episode.get_initial_state(),
           states=states,metadata={'is_relative':False}))
    if not report.completed or len(obs.rows)!=len(states):
        raise RuntimeError(f'State rendering aborted after {len(obs.rows)} frames: {report}')
    assert obs.index==COUNT
    data={k:np.stack([r[k] for r in obs.rows]) for k in obs.rows[0]}
    with (folder/'capture.tmp').open('xb') as f:np.savez(f,**data)
    (folder/'capture.tmp').replace(folder/'capture.npz')
    print('Observation-only dataset complete',report,flush=True)
def run():
    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    assert __debug__ and os.environ['ECM_EXPERIMENT']=='night-generalist-render-v2'
    assert SHARD in ('0','1') and os.environ['SLURM_ARRAY_JOB_ID'].isdigit()
    folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/SHARD
    args=upstream._build_parser().parse_args()
    assert args.replay_mode=='state' and args.record and args.enable_full_local_scene and args.headless
    assert Path(args.dataset_file)==INPUT and Path(args.layout)==folder/'scene/scene04_1.usd'
    handler=HDF5DatasetFileHandler()
    handler.open(str(INPUT),mode='r')
    assert handler.get_num_episodes()==1 and not handler.is_legacy_quaternion_format()
    params=json.loads(handler._hdf5_data_group.attrs['env_args'])
    assert params['scene_backend']==params['task_backend']=='local' and args.device=='cpu'
    assert params['task_name']=='ChamberServiceTask' and params['robot_name']=='Galbot-Mobile'
    launcher=upstream.AppLauncher(args)
    app=launcher.app
    env=None
    try:
        from robofinals.utils.env import discover_and_import_robofinals_modules
        discover_and_import_robofinals_modules()
        from robofinals.core.compat import CompatibilityLayer
        CompatibilityLayer(backend=getattr(args,'physics_backend',None)).enable()
        from robofinals.utils.place_utils.env_utils import reset_physx
        env=upstream._build_local_env(args,launcher,params,params['task_name'],params['robot_name'],
              args.layout,'demo_0',scene_backend='local',task_backend='local')
        reset_physx(env)
        env.reset(seed=env.cfg.seed)
        # Preserve the upstream read-only full-scene re-render convention for the duplicate mesh.
        # Only this isolated training render stage is affected. No changes to files or evaluation.
        from pxr import UsdGeom
        floor=env.sim.stage.GetPrimAtPath('/World/envs/env_0/Scene/FlatGrid/Environment/Geometry')
        assert floor.IsValid()
        if SHARD=='0':
            UsdGeom.Imageable(floor).MakeInvisible()
            print('Using upstream replay duplicate-grid suppression',flush=True)
        else:
            print('Unmodified local scene grid visibility',flush=True)
        episode=upstream._load_replay_episode(handler,'demo_0',env.device,'state')
        capture(env,episode,folder,app)
    finally:
        handler.close()
        if env is not None:env.close()
        app.close()
if __name__=='__main__':run()

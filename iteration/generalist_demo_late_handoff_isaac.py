"""Short probes with strict pose, finger and sensor readback before first prediction."""
from pathlib import Path
import os,sys,socket,json,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generalist_demo_late_isaac import upstream,read_state,restore,interact,OBSERVATION_SCHEMA,CAMS
from generalist_demo_late_wire import PROJECT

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
        env=upstream._build_local_env(args,launcher,params,params['task_name'],params['robot_name'],
                 args.layout,'demo_0',scene_backend='local',task_backend='local')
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
    finally:
        sock.close()
        if env is not None:env.close()
        app.close()
if __name__=='__main__':run()


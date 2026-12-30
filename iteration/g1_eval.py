"""One unassisted GR00T evaluation from the simulator's first reset.
The simulator gets the scene setting. The network receives only the three RGB
streams, joint state and one fixed instruction. Scoring is read after shutdown.
"""
from pathlib import Path
import hashlib, json, os, socket, subprocess, sys, time
import grpc
import numpy as np
from galbot_client.client import Session, PolicyClient, pb
from galbot_client.g1 import G1, TASK, CAMERAS

def read(p):
    return json.loads(Path(p).read_text())

def save(p,data):
    p=Path(p)
    t=p.with_suffix('.writing')
    t.write_text(json.dumps(data,indent=2))
    t.replace(p)

class Trace:
    def __init__(self, backend):
        self.backend=backend
        self.chunks=[]
        self.native=[]
        self.frames=[]
        self.rows=[]

    def predict(self,obs,states):
        assert len(states)==1
        names=[k for k,_ in CAMERAS.values()]
        data={k:obs[k] for k in names+['joint_pos']}
        prediction=self.backend.predict(data,states)
        assert prediction.shape==(1,16,20) and prediction.dtype==np.float32
        self.native.append(self.backend.last_prediction[0].copy())
        self.frames.append([hashlib.sha256(np.ascontiguousarray(obs[k][0])).hexdigest() for k in names])
        self.rows.append([obs[k][0].copy() for k in ('joint_pos','eef_pos','eef_quat','gripper_pos','actions')])
        self.chunks.append(prediction[0].copy())
        return prediction

def isolated_scene(root,run,config):
    """Keep the official loader's writable *_enabled.usd local to this one process."""
    source=(root/config['layout']).resolve(strict=True)
    assert source.name=='scene04_1.usd'
    assert source.parent==(root/'ecm2027_sim_track/robofinals/data/assets/Scene').resolve()
    assets=run/'data/assets'
    scene=assets/'Scene'
    scene.mkdir(parents=True)
    for parent,dest in [(source.parent.parent,assets),(source.parent,scene)]:
        for folder in parent.iterdir():
            if folder.is_dir() and folder!=source.parent:
                (dest/folder.name).symlink_to(folder.resolve(strict=True),target_is_directory=True)
    path=scene/source.name
    data=source.read_bytes()
    path.write_bytes(data)
    assert path.read_bytes()==data
    config['layout']=str(path)
    save(run/'layout-origin.json',dict(source=str(source),sha256=hashlib.sha256(data).hexdigest()))

def test(root,folder,spec):
    started=time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    run=folder/'run'
    run.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHON_BIN','LD_LIBRARY_PATH','VIRTUAL_ENV','ECM_CHECKPOINT')}
    env.update(PYTHONPATH=f'{root}/.cache/tree-libs:{root}:{root}/iteration',
               PYTHON_BIN=str(root/'ecm2027_sim_track/.venv/bin/python'))
    if env.get('G1_OLD_LIB'): env['LD_LIBRARY_PATH']=env['G1_OLD_LIB']
    config=read(root/'chamber_server.local.json')
    assert config['num_envs']==1
    config['seed']=int(spec['scene'])
    isolated_scene(root,run,config)
    save(run/'local-scene.json',config)
    cmd=['./run_sim.sh',f'--ipc_port={port}','--eval_record_dir',str(run/'episodes'),
         '--eval_metrics_path',str(run/'metrics.json'),'--eval_env_config',str(run/'local-scene.json')]
    steps=spec['steps'];prefix=spec['prefix']
    assert spec['rate']==50 and 1<=prefix<=16 and 1<=steps<=45000
    with (run/'server.log').open('xb') as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=root)
        try:
            backend=G1(str(root/spec['checkpoint']),device='cuda:0',seed=spec['rng'],steps=spec['flow_steps'])
            model=Trace(backend)
            options=[('grpc.max_receive_message_length',64<<20),('grpc.enable_retries',0)]
            with grpc.insecure_channel(f'127.0.0.1:{port}',options=options) as channel:
                ready=grpc.channel_ready_future(channel)
                for _ in range(90):
                    if server.poll() is not None:raise RuntimeError(f'Simulator exited {server.returncode}. See {run}/server.log')
                    try:
                        ready.result(timeout=5)
                        break
                    except grpc.FutureTimeoutError:continue
                else:raise TimeoutError('simulator startup')
                client=PolicyClient(channel)
                first=client.get_observation(pb.Empty(),timeout=180)
                assert len(first.observations)==1
                adapter=Session(model,first,prefix=prefix,wire_dim=20)
                assert not adapter.echo.any()
                t0=time.monotonic()
                for tick in range(steps):
                    req=adapter.request()
                    result=client.step(req,timeout=120)
                    adapter.receive(result,advanced=True)
                    done=bool(result.terminated[0] or result.truncated[0])
                    if tick==0 or (tick+1)%100==0 or done or tick+1==steps:
                        progress=dict(tick=tick+1,queries=len(model.chunks),elapsed=time.monotonic()-t0)
                        save(folder/'progress.json',progress)
                        print('elapsed',progress,flush=True)
                    if done:break
        finally:
            if server.poll() is None:
                server.terminate()
                try:server.wait(timeout=80)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    n=tick+1
    score=next(run.glob('episodes/*/env_0000/episode_000000/score.json'),None) if done else None
    m=read(score) if score else read(run/'metrics.json')['chamber_process']
    if 'episode_steps' in m: assert m['episode_steps']==n
    assert abs(m['episode_sim_time_s']-n/50)<1.e-4
    events=next(run.glob('episodes/*/env_0000/episode_000000/events.jsonl'))
    actual=[];hits={}
    with events.open() as f:
        for line in f:
            row=json.loads(line)
            if row['type']=='action':actual.append(row['values'])
            if row['type']=='score_point':hits[row['point']]=float(row['sim_time_s'])
    assert len(actual)==n and len(model.chunks)==(n+prefix-1)//prefix
    issued=np.stack(model.chunks)[:,:prefix].reshape(-1,20)[:n]
    error=float(np.max(np.abs(issued-np.asarray(actual))))
    assert error<1.e-5 and int(m['process_score'])==len(hits)
    assert {k for k,v in m['points'].items() if v}==set(hits)
    idx=np.arange(n);mapping=np.stack([idx//prefix,idx%prefix],axis=1)
    np.savez(folder/'trace.npz',cmd=issued,chunks=model.chunks,native=model.native,mapping=mapping,frames=model.frames)
    q,p,r,g,prev=[np.stack(v) for v in zip(*model.rows)]
    np.savez(folder/'robot.npz',q=q,p=p,r=r,g=g,prev=prev,tick=idx[::prefix])
    save(folder/'source.json',dict(prompt=TASK,**spec))
    closed=issued[:,15]<0
    down=np.flatnonzero(closed&~np.r_[False,closed[:-1]])
    up=np.flatnonzero(~closed&np.r_[False,closed[:-1]])
    first=int(down[0]) if len(down) else None
    stable=hits.get('1b_lid_stable_open')
    early=first is not None and (stable is None or first/50<stable)
    report=dict(scene=spec['scene'],variant=spec['variant'],assisted=False,controller='model-only',
        prompts=1,queries=len(model.chunks),events=hits,stable=stable,first_close=first,
        premature=early,closes=down.tolist(),opens=up.tolist(),max_command_difference=error,
        steps=n,complete=done,success=bool(m['process_score']==13),rate=50,prefix=prefix,points=m['points'],score=m['process_score'],
        terminated=bool(result.terminated[0]),truncated=bool(result.truncated[0]),
        elapsed=time.monotonic()-started)
    save(folder/'summary.json',report)
    print(report)

if __name__=='__main__':
    root=Path(os.environ['G1_PROJECT'])
    folder=Path(sys.argv[1])
    test(root,folder,read(folder.parent/'cases.json')[int(sys.argv[2])])

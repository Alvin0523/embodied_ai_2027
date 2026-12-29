"""Paired short GR00T rollouts. Only completed runs count as full scores."""
import os,sys,time,subprocess,socket,json,tempfile
from pathlib import Path
from runtime_paths import root as runtime
import hashlib
def save(p,data):
    p=Path(p)
    t=p.with_suffix('.writing')
    t.write_text(json.dumps(data,indent=2))
    t.replace(p)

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


sys.path.extend(['ecm2027_sim_track','ecm2027_sim_track/examples/policy_docker','ecm2027_sim_track/.venv/lib/python3.12/site-packages'])
from example_policy import grpc,PolicyClient,pb,decode

def schedule(step,prefix,rate=30):
    index=step*rate//50
    return index%prefix,step==0 or index//prefix!=((step-1)*rate//50)//prefix
def run(model,folder,prefix,steps,rate=30,*,local_scene_seed=None):
    folder=Path(folder).resolve()
    folder.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    path=folder/'metrics.json'
    cmd=['./run_sim.sh',f'--ipc_port={port}','--eval_record_dir',str(folder/'episodes'),'--eval_metrics_path',str(path)]
    # Only the local test harness creates a seeded scene. The challenge client
    # never sets reset parameters, and the seed is not a policy input.
    if local_scene_seed is not None:
        assert isinstance(local_scene_seed,int) and 0<=local_scene_seed<=10000
        cfg=json.loads(Path('chamber_server.local.json').read_text())
        isolated_scene(Path.cwd().resolve(),folder,cfg)
        config=folder/'local-scene.json'
        config.write_text(json.dumps(dict(cfg,seed=local_scene_seed),indent=2))
        cmd.extend(['--eval_env_config',str(config)])
    print('Starting',folder)
    with (folder/'server.log').open('w') as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            with grpc.insecure_channel(f'127.0.0.1:{port}',options=[('grpc.max_receive_message_length',64<<20)]) as channel:
                ready=grpc.channel_ready_future(channel)
                for _ in range(90):
                    if server.poll() is not None:raise RuntimeError(f'Server exited. See {folder}/server.log')
                    try:
                        ready.result(timeout=5)
                        break
                    except grpc.FutureTimeoutError:continue
                else:raise TimeoutError('simulator startup')
                client=PolicyClient(channel)
                transition=client.get_observation(pb.Empty(),timeout=180)
                assert len(transition.observations)==1
                session=model.wire_session(transition) if hasattr(model,"wire_session")else None
                early=None
                t0=time.time()
                for step in range(steps):
                    idx,refresh=schedule(step,prefix,rate)
                    if refresh:
                        if session is None:actions=model.predict(decode(transition.observations[0]))
                        if step%100==0:save(folder/'progress.json',dict(tick=step,elapsed=time.time()-t0))
                    request=session.request() if session is not None else pb.ActionBatch(actions=[pb.Action(values=actions[idx].tolist())])
                    transition=client.step(request,timeout=120)
                    if session is not None:session.receive(transition,advanced=True)
                    if (step+1)%250==0:print(folder.name,step+1,flush=True)
                    if transition.terminated[0] or transition.truncated[0]:break
                    if (step+1)%prefix==0 and hasattr(model,'preview_reason'):
                        early=model.preview_reason(step+1)
                        if early:break
                complete=bool(transition.terminated[0] or transition.truncated[0])
        finally:
            if server.poll() is None:
                server.terminate()
                try:server.wait(timeout=60)
                except subprocess.TimeoutExpired:server.kill(); server.wait()
    # The evaluator writes metrics during graceful SIGTERM shutdown.
    if complete:
        score_path=next(folder.glob('episodes/*/env_0000/episode_000000/score.json'),None)
    else:
        score_path=None
    m=json.loads(score_path.read_text()) if score_path else json.loads(path.read_text())['chamber_process']
    if m['episode_steps']!=step+1:raise RuntimeError(f'Unexpected step count in {folder}')
    result=dict(directory=folder.name,early_stop=early,complete=complete,steps=step+1,rate=rate,prefix=prefix,points=m['points'],score=m['process_score'])
    result.update(terminated=bool(transition.terminated[0]),truncated=bool(transition.truncated[0]))
    print(result)
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    return result

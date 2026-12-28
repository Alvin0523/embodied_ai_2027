"""Paired short GR00T rollouts. Only completed runs count as full scores."""
import os,sys,time,subprocess,socket,json,tempfile
from pathlib import Path
from runtime_paths import root as runtime
from policy import Policy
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
                for step in range(steps):
                    idx,refresh=schedule(step,prefix,rate)
                    if refresh:actions=model.predict(decode(transition.observations[0]))
                    transition=client.step(pb.ActionBatch(actions=[pb.Action(values=actions[idx].tolist())]),timeout=120)
                    if (step+1)%250==0:print(folder.name,step+1,flush=True)
                    if transition.terminated[0] or transition.truncated[0]:break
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
    result=dict(directory=folder.name,complete=complete,steps=step+1,rate=rate,prefix=prefix,points=m['points'],score=m['process_score'])
    result.update(terminated=bool(transition.terminated[0]),truncated=bool(transition.truncated[0]))
    print(result)
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    return result
def sweep(root,models,run_trial=run,loader=Policy):
    results=[]
    def trial(label,prefix,steps):
        print('Testing',label,'prefix',prefix,'limit',steps)
        model=loader(models[label],'cuda')
        name=f'{label}-{prefix}-'+('full' if steps==45000 else 'preview')
        entry=run_trial(model,root/name,prefix,steps)
        entry.update(model=label,weights=str(models[label]))
        results.append(entry)
        temp=root/'summary.tmp'
        temp.write_text(json.dumps(results,indent=2))
        temp.replace(root/'summary.json')
    def rank(x):
        return (x['points']['1b_lid_stable_open'],x['score'],x['model']!='pilot')
    for key in models:
        trial(key,8,3750)
    winner=max(results,key=rank)['model']
    for n in [4,16]:
        trial(winner,n,3750)
    best=max(results,key=rank)
    if best['points']['1b_lid_stable_open'] and not best['complete']:
        trial(best['model'],best['prefix'],45000)
    elif not best['points']['1b_lid_stable_open']:
        print('No stable opening in the 75-second diagnostic runs. Skipping the long run.')
    print('Finished. Results',root/'summary.json')
def main():
    root=Path(sys.argv[1])
    ranking=json.loads((root/'training.json').read_text())
    ridge=next(r['name'] for r in ranking if r['name'].startswith('ridge-'))
    sweep(root,{'expanded':root/(ridge+'.pt'),'adamw':root/'adamw.pt','pilot':(runtime/'final/decoder.pt')})
if __name__=='__main__':main()

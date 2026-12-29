"""One finite run using the verified unpacked entrypoint with local evaluator only.

This tests the actual packaged Python, GPU inference and gRPC. Host NVIDIA
libraries supply the driver. Docker namespace and user switching are outside this test.
"""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,re,socket,subprocess as sp,sys,tempfile,time
from confirm_watch import atomic,stamp,shell
from hybrid_budget import available,queue
from hybrid_launch import D,H,alive,LIMIT
BASE=H.parent/'hybrid-release'
def read(p):return json.loads(p.read_text())
def checked(tag):
    assert __debug__ and re.fullmatch(r'r[0-9]+',tag)
    p=BASE/tag/'private'
    proof=read(p/'verification.json')
    receipt=read(p/'receipt.json')
    assert proof['status']=='verified' and proof['rootless_unpack'] and proof['inventory_match']
    assert proof['credential_pattern_matches']==proof['private_path_matches']==0
    assert proof['archive_sha256']==receipt['sha256']==read(p/'readers.json')['archive_sha256']
    cfg=p/'build/oci/blobs/sha256'/receipt['config'][7:]
    assert 'sha256:'+hashlib.sha256(cfg.read_bytes()).hexdigest()==receipt['config']
    conf=read(cfg)['config']
    assert conf['User']=='65532:65532' and conf['WorkingDir']=='/app'
    assert conf['Entrypoint']==['/opt/python/bin/python3.12','-Bu','-m','galbot_client'] and not conf['Cmd']
    root=(p/'bundle/rootfs').resolve(strict=True)
    assert read(root/'app/hybrid-profile.json')==read(p/'provenance.json')['profile']
    return root,receipt,conf

def submit(tag,name):
    assert re.fullmatch('[a-z0-9-]{1,30}',name)
    root,receipt,conf=checked(tag)
    dest=BASE/tag/name
    sha=receipt['sha256']
    seed=int(hashlib.sha256((sha+'ECM local validation').encode()).hexdigest()[:8],16)%10001
    known={r['scene'] for p in H.glob('*/plan.json') for r in read(p)}
    while seed in known:seed=(seed+1)%10001
    # Only the local server is given a start. Reproduce an earlier packaging
    # failure before trying the positive control which exercises the last steps.
    kind='fresh start'
    if tag=='r06' and name=='inference':
        seed=read(BASE/'r05/inference/check.json')['seed']
        kind='repeat of the r05 failure'
    elif name=='confirm':
        seed=read(H/'whole-client/plan.json')[2]['scene']
        kind='previously completed development start'
    with (D/'match-submit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert alive() and time.time()+51*60<LIMIT
        if (dest/'job.id').exists():return
        if available(queue())<1:
            print('Waiting for one free allocation')
            return
        dest.mkdir(exist_ok=True)
        atomic(dest/'check.json',json.dumps(dict(seed=seed,archive_sha256=sha,tag=tag,name=name)))
        assert available(queue())>=1
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--gres=gpu:1','--no-requeue',
            '--time=50','--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(dest/'local-%j.log'),'pilot/hybrid_package_check.sh',tag,name,sha).split(';')[0].strip()
        assert job.isdigit()
        atomic(dest/'job.id',job)
        from htx_jobs import record
        record(job,'ecm-hyb-pkg-'+tag)
        print(stamp(),job,tag,name,flush=True)
        with Path('log.md').open('a')as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Local GPU verification of {tag}\n\nJob {job} tests the unpacked entrypoint over local gRPC on a {kind}. The simulator seed {seed} is held by the server. The client environment contains only packaged configuration, GPU selection and loopback endpoint. Kernel isolation and Docker runtime still need independent checks.\n')

def driver_files(tmp):
    # Expose driver libraries from this node, never host Python, CUDA runtime or weights.
    for line in sp.check_output(['/sbin/ldconfig','-p'],text=True).splitlines():
        m=re.match(r'\s*(lib(?:cuda|nvidia-[a-zA-Z0-9_-]+)\.so[.0-9]*)\s+\(.*x86-64.*\) => (/.+)$',line)
        if not m:continue
        dest=tmp/m.group(1)
        if not dest.exists():dest.symlink_to(Path(m.group(2)).resolve(strict=True))
    assert (tmp/'libcuda.so.1').exists()

def launch(root,conf,port,work,logs):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu and ',' not in gpu and gpu!='-1'
    driver_files(work)
    env=dict(z.split('=',1)for z in conf['Env'])
    env.update(HOME=str(work),TMPDIR=str(work),HF_HOME=str(work/'hf'),CUDA_VISIBLE_DEVICES=gpu,
              ECM27_EVAL_ENDPOINT=f'127.0.0.1:{port}',PATH=f'{root}/opt/python/bin:{root}/usr/bin')
    ld=root/'usr/lib/x86_64-linux-gnu'
    cmd=[ld/'ld-linux-x86-64.so.2','--inhibit-cache','--library-path',f'{ld}:{root}/opt/python/lib:{work}',
         root/conf['Entrypoint'][0][1:],*conf['Entrypoint'][1:]]
    return sp.Popen(cmd,env=env,cwd=root/'app',stdout=logs,stderr=sp.STDOUT)

def stop(child):
    if child is None or child.poll() is not None:return
    child.terminate()
    try:child.wait(timeout=55)
    except sp.TimeoutExpired:
        child.kill()
        child.wait()

def monitor(folder,server,client,*,panel=False):
    points={}
    prev=None
    step=repeat=offset=0
    idle=False
    begin=progress=time.monotonic()
    ended='time bound'
    while time.monotonic()-begin<2600:
        # Drain the final complete event records before examining process status.
        # The server can exit normally as soon as it records the last score.
        if not alive():ended='stopped';break
        if time.monotonic()-progress>420:raise RuntimeError('no progress for 420s')
        files=sorted(folder.glob('episodes/*/env_0000/episode_000000/events.jsonl'))
        if files:
            assert len(files)==1
            with files[0].open('rb')as f:
                f.seek(offset)
                while row:=f.readline():
                    if not row.endswith(b'\n'):break
                    offset=f.tell()
                    ev=json.loads(row)
                    if ev['type']=='action':
                        v=ev['values']
                        assert len(v)==20 and ev['step']==step+1
                        repeat=repeat+1 if v==prev else 0
                        prev=v
                        idle |= repeat>=(1400 if panel else 160)
                        step+=1
                        progress=time.monotonic()
                        if step%500==0:print('step',step,flush=True)
                    elif ev['type']=='score_point':
                        assert ev['point']not in points
                        points[ev['point']]=ev['sim_time_s']
                        print('scored',ev['point'],ev['sim_time_s'],flush=True)
            if len(points)==13:ended='complete';break
            if idle:ended='motion stopped';break
            if step>=14500:ended='test window';break
        if client.poll() is not None or server.poll() is not None:
            ended='process ended'
            break
        time.sleep(1.5)
    return dict(events=points,steps=step,reason=ended,seconds=time.monotonic()-begin)

def event_summary(folder,*,limit=14500,stall=1400):
    """Drain/reset-proof accounting of the first episode after both processes exit."""
    path,=folder.glob('episodes/*/env_0000/episode_000000/events.jsonl')
    steps=repeat=0
    prev=None
    points={}
    finish=None
    cap=None
    for line in path.open():
        event=json.loads(line)
        if event['type']=='action':
            values=event['values']
            assert finish is None and len(values)==20 and event['step']==steps+1
            steps+=1
            repeat=repeat+1 if values==prev else 0
            prev=values
            if cap is None:
                if repeat>=stall:cap=(steps,'motion stopped')
                elif steps>=limit:cap=(steps,'test window')
        elif event['type']=='score_point':
            assert event['point'] not in points
            points[event['point']]=event['sim_time_s']
        elif event['type'] in ('episode_finished','episode_interrupted'):
            assert finish is None
            finish=event['reason']
    assert steps and finish and len(points)<=13
    assert read(path.parent/'manifest.json')['recorded_steps']==steps
    times=list(points.values())
    assert sorted(times)==times and all(0<=t<=steps/50+.0201 for t in times)
    # The client can automatically receive the next episode before shutdown.
    # Its live scoreboard may already describe a new state.
    metrics=read(folder/'metrics.json')['chamber_process']
    score=read(path.parent/'score.json')
    def verify(row):
        assert len(row['points'])==13
        assert row['process_score']==len(points)==sum(row['points'].values())
        assert set(points)=={k for k,v in row['points'].items()if v}
        assert row.get('episode_steps',steps)==steps
        assert abs(row['episode_sim_time_s']-steps/50.)<.021
    verify(score)
    assert score['end_reason']==finish
    done=metrics.get('finished_episodes') or []
    extra=sum(1 for f in path.parent.parent.glob('episode_*/events.jsonl') if f!=path
                  for line in f.open() if json.loads(line)['type']=='action')
    if done:
        verify(done[0])
    else:
        assert not extra
        verify(metrics)
    complete=bool(score.get('terminated',False) and not score.get('truncated',False)
                  and score.get('success',False))
    assert (len(points)==13)==complete
    last,reason=cap or (steps,None)
    eligible={k:v for k,v in points.items()if v<=last/50.+1.e-5}
    return dict(events=eligible,steps=last,score=len(eligible),complete=complete and len(eligible)==13,
                raw_steps=steps,raw_score=len(points),raw_events=points,endpoint=finish,cutoff=reason,
                additional_steps=extra,last_repeat=repeat,recorded_episodes=len(done))

def final_result(folder,observed,*,panel=True):
    summary=event_summary(folder,stall=1400 if panel else 160)
    assert all(summary['raw_events'].get(k)==v for k,v in observed['events'].items())
    assert summary['raw_steps']>=observed['steps']
    out=dict(observed,**summary)
    if out['complete']:
        out['reason']='complete'
    elif out['cutoff']:
        out['reason']=out['cutoff']
    elif out['reason']=='process ended':
        assert summary['endpoint'] not in ('service_shutdown','interrupted')
        out['reason']=summary['endpoint']
    return out

def run(tag,name,sha):
    from hybrid_benchmark import isolated_scene
    root,receipt,conf=checked(tag)
    folder=(BASE/tag/name).resolve()
    req=read(folder/'check.json')
    assert sha==receipt['sha256']==req['archive_sha256'] and alive()
    assert os.environ['SLURM_JOB_ID']==(folder/'job.id').read_text().strip()
    cmd=['./run_sim.sh']
    cfg=read(Path('chamber_server.local.json'))
    isolated_scene(Path.cwd().resolve(),folder,cfg)
    config=folder/'local-scene.json'
    atomic(config,json.dumps(dict(cfg,seed=req['seed'])))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cmd+=['--ipc_port',str(port),'--eval_record_dir',str(folder/'episodes'),
        '--eval_env_config',str(config),'--eval_metrics_path',str(folder/'metrics.json'),
        '--eval_wall_timeout_minutes','46']
    server=client=None
    with tempfile.TemporaryDirectory(dir=folder)as tmp,(folder/'server.log').open('w')as s,(folder/'participant.log').open('w')as c:
        try:
            server=sp.Popen(cmd,stdout=s,stderr=sp.STDOUT)
            client=launch(root,conf,port,Path(tmp),c)
            result=monitor(folder,server,client,panel='registration' in req)
        finally:
            stop(client)
            stop(server)
    result=final_result(folder,result,panel='registration' in req)
    result.update(**req)
    atomic(folder/'summary.json',json.dumps(result,indent=2))
    print('Unpacked GPU + loopback gRPC',result,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='submit':submit(*sys.argv[2:])
    elif sys.argv[1]=='check':print(checked(sys.argv[2])[1]['sha256'])
    elif sys.argv[1]=='run':run(*sys.argv[2:])
    else:raise ValueError('unknown mode')

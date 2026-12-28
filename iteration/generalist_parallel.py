"""Bounded two-episode throughput experiment in one GPU allocation.

Both child processes have their own GR00T model, process state, camera data,
server port and recording folder. No observation or action sharing.
"""
import json,sys,os,time,subprocess
from pathlib import Path
from night_start import allowed,checksum
from confirm_watch import atomic,read

def run_pair(entry):
    assert len(sys.argv)==1 and int(os.environ['SLURM_CPUS_PER_TASK'])>=8
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    idx=os.environ['SLURM_ARRAY_TASK_ID']
    folder=root/os.environ['SLURM_ARRAY_JOB_ID']/idx
    row=read(root/'plan.json')[int(idx)]
    assert row['kind']=='pair' and allowed(root) and allowed(root.parent/'generalist')
    cases=row['cases']
    assert len(cases)==2 and len({c['scene'] for c in cases})==2
    for key in ('sha256','variant','prefix','rate','steps','checkpoint','files'):
        assert cases[0][key]==cases[1][key]
    for path,digest in cases[0]['files'].items():assert checksum(Path(path))==digest
    folder.mkdir(parents=True)
    started=time.monotonic()
    workers=[]
    for side,case in enumerate(cases):
        xd=Path(os.environ['XDG_RUNTIME_DIR'])/str(side)
        xd.mkdir(mode=0o700)
        env=dict(os.environ,XDG_RUNTIME_DIR=str(xd),MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        log=folder/f'scene-{side}.log'
        with log.open('xb')as out:
            p=subprocess.Popen([sys.executable,'-B','-u',entry,str(side)],env=env,stdout=out,stderr=subprocess.STDOUT)
        print('Isolated simulation',p.pid,case['variant'],case['scene'],log,flush=True)
        workers.append(p)
    codes=[p.wait()for p in workers]
    elapsed=time.monotonic()-started
    if codes!=[0,0]:
        for side,code in enumerate(codes):
            if code:
                lines=(folder/f'scene-{side}.log').read_text().splitlines()
                print('Worker failure',side,code,'\n'+'\n'.join(lines[-15:]),flush=True)
        raise RuntimeError('Paired evaluation failed, inspect each outcome')
    summaries=[read(folder/str(side)/'summary.json') for side in range(2)]
    for spec,out in zip(cases,summaries):
        assert spec['scene']==out['scene'] and spec['variant']==out['variant']
        assert out['controller']=='model-only' and not out['assisted'] and out['max_command_difference']<1.e-5
    timing=[read(folder/str(s)/'timing.json') for s in range(2)]
    assert len({t['port'] for t in timing})==2 and [t['pid'] for t in timing]==[w.pid for w in workers]
    assert max(t['start']for t in timing)<min(t['end']for t in timing)
    result=dict(timing=timing,study='pair',elapsed=elapsed,steps_per_s=sum(s['steps']for s in summaries)/elapsed,
                cases=[{k:s[k]for k in ('scene','variant','score','first_close','stable','steps','complete','max_command_difference')}for s in summaries])
    atomic(folder/'summary.json',json.dumps(result,indent=2,allow_nan=False))
    print('PASS',result,flush=True)

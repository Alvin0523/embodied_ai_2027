"""Two isolated simulation instances in an explicitly sized, single-GPU allocation."""
import json,os,sys,time,subprocess,tempfile
from pathlib import Path
from hybrid_launch import H,read,atomic,verify,alive

def cases(plan,k):
    assert len(plan)%2==0 and 0<=k<len(plan)//2
    n=2*k
    a,b=plan[n:n+2]
    if len(plan)==20:
        # Same uniform participant on distinct starts. These are whole
        # evaluations, independent of the randomized intervention protocol.
        assert len({r['scene'] for r in plan})==20
        assert a['interface']=='participant'
        if a['wallctl']=='repress':
            assert a.get('final_support') is True and a['release_guard']=='clear'
            assert a['wrist_response'] is True and a['surface_checks'] is True
        else:
            assert a['wallctl'] in ('supported','verified','motion','soft_load')
        assert not set(('learn_draw','probe_arm','probe_pair','probe_weights','demo_descent','check_fingers')).intersection(a)
        assert all(r==dict(a,scene=r['scene']) for r in plan)
        return n,n+1
    if a['development_group']=='relief_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        ref,alt=(b,a) if a['probe_arm']else (a,b)
        assert ref['probe_pair']==k and ref['wallctl']=='coordinated' and ref['release_guard']=='both'
        assert alt==dict(ref,probe_arm=1,release_guard='unwind_only')
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers','wrist_response','surface_checks')).intersection(ref)
        return n,n+1
    if a['development_group']=='fixture_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        ref,alt=(b,a) if a['probe_arm']else (a,b)
        assert ref['probe_pair']==k and ref['wallctl']=='coordinated' and ref['release_guard']=='both'
        assert alt==dict(ref,probe_arm=1,release_guard='probe')
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers','wrist_response','surface_checks')).intersection(ref)
        return (n,n+1)
    if a['development_group']=='shaft_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        assert a==dict(b,probe_arm=a['probe_arm'],wrist_response=a['wrist_response'])
        assert all(r['wrist_response']is bool(r['probe_arm']) for r in (a,b))
        assert a['probe_pair']==k and a['wallctl']=='coordinated'
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers','early_descent')).intersection(a)
        return (n,n+1)
    if a['development_group']=='recovery_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        ref,alt=(b,a) if a['probe_arm']else (a,b)
        assert ref['probe_pair']==k and ref['wallctl']=='coordinated'
        assert ref['release_guard']=='both' and ref['surface_checks']is False
        assert alt==dict(ref,probe_arm=1,surface_checks=True,wallctl='repress',release_guard='clear')
        assert not set(('learn_draw','probe_weights','demo_descent','check_fingers')).intersection(ref)
        return (n,n+1)
    if a['development_group']=='finger_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        assert a==dict(b,probe_arm=a['probe_arm'],check_fingers=a['check_fingers'])
        assert all(r['check_fingers']is bool(r['probe_arm'])for r in (a,b))
        assert 'learn_draw'not in a and a['probe_pair']==k
        return (n,n+1)
    if a['development_group']=='vertical_pilot':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        assert a==dict(b,probe_arm=a['probe_arm'],demo_descent=a['demo_descent'])
        assert all(r['demo_descent']==bool(r['probe_arm'])for r in [a,b])
        assert 'learn_draw'not in a and a['probe_pair']==k
        return (n,n+1)
    if a['development_group']=='frozen_residual':
        assert {a['probe_arm'],b['probe_arm']}=={0,1}
        assert a==dict(b,probe_arm=a['probe_arm'],probe_weights=a['probe_weights'])
        assert not any((b if a['probe_arm']else a)['probe_weights'])
        assert 'learn_draw'not in a and a['probe_pair']==k
        return (n,n+1)
    assert a['development_group']=='randomized_training'
    assert {a['learn_draw'],b['learn_draw']}=={0,1} and a==dict(b,learn_draw=a['learn_draw'])
    return (n,n+1)

def main():
    assert __debug__ and alive()
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=16
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    job=os.environ['SLURM_ARRAY_JOB_ID']
    task=int(os.environ['SLURM_ARRAY_TASK_ID'])
    root=H/os.environ['ECM_EXPERIMENT']
    verify(root,os.environ['HYBRID_LOCK'])
    entry=root/'source/iteration/hybrid_trial.py'
    folder=root/job
    folder.mkdir(exist_ok=True)
    plan=read(root/'plan.json')
    pair=cases(plan,task)
    workers=[]
    then=time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.environ['XDG_RUNTIME_DIR'])as temp:
        try:
            for i in pair:
                d=Path(temp)/str(i)
                d.mkdir(mode=0o700)
                env=dict(os.environ,XDG_RUNTIME_DIR=str(d),OMP_NUM_THREADS='3',
                         MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',GALBOT_LEARN_ROW=str(i))
                log=root/'logs'/f'learn-{job}-{i}.log'
                assert not (folder/str(i)/'summary.json').exists()
                with log.open('xb')as output:
                    p=subprocess.Popen([sys.executable,'-Bu',str(entry)],env=env,
                                stdout=output,stderr=subprocess.STDOUT)
                    print('trial',i,'PID',p.pid,'stdout',log,flush=True)
                    workers.append(p)
            codes=[w.wait()for w in workers]
            assert codes==[0,0],codes
        finally:
            for w in workers:
                if w.poll()is None:w.terminate()
    done=[read(folder/str(i)/'summary.json') for i in pair]
    sec=time.monotonic()-then
    for i,r in zip(pair,done):
        assert r['scene']==plan[i]['scene'] and not r['assisted'] and r['client']=='galbot_client.Session'
        if len(plan)==20:
            assert not set(('training_only','probe_pair','probe_arm')).intersection(r)
        elif 'learn_draw'in plan[i]:
            assert r['training_only'] and r['learning_draw']==plan[i]['learn_draw']
        else:
            assert not r['training_only'] and r['probe_arm']==plan[i]['probe_arm']
    result=dict(job=job,trial=list(pair),seconds=sec,steps=[r['steps']for r in done],
                steps_per_second=sum(r['steps']for r in done)/sec)
    atomic(folder/f'speed-{task}.json',json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':main()

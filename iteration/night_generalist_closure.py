"""Two extended measured-anchor closure probes. No prior rollout state is loaded into the model."""
from pathlib import Path
import sys,os,json,shutil
import numpy as np
from night_generalist_isolated import PROJECT,CODE,ENTRY,folder_root,worker,sha,emit,test_wire
ROOT=folder_root('night-generalist-handoff-closure400')
BASE=folder_root('night-generalist-handoff-v4')
CASES=(7,5)

def check(write):
    assert __debug__ and (BASE/'job.id').read_text().strip()=='95498'
    if write:assert not (ROOT/'job.id').exists()
    dispatch=json.loads((BASE/'dispatch.json').read_text())
    assert sha(BASE/'plan.json')==dispatch['plan_hash']
    assert sha(CODE/'night_generalist_handoff.py')==dispatch['entry_hash']
    rows=[]
    for idx in CASES:
        old=json.loads((BASE/'plan.json').read_text())[idx]
        assert old['probe']=='closure' and old['variant']=='measured-2519' and old['steps']==180
        assert (old['episode'],old['start'])==((1,4296) if idx==7 else (541,4592))
        assert old['assisted'] and not old['official'] and old['prefix']==4 and old['rate']==50
        inputs={}
        for rel,digest in old['inputs'].items():
            src=PROJECT/rel;assert sha(src)==digest
            dst=ROOT/src.relative_to(BASE)
            if write:
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dst)
            assert sha(dst)==digest
            inputs[str(dst.relative_to(PROJECT))]=digest
        files=dict(old['files'])
        for p in (Path(__file__).resolve(),ENTRY,CODE/'night_generalist_isolated.py',
                  CODE/'night_generalist_handoff.py',BASE/'plan.json',BASE/'dispatch.json'):
            files[str(p.relative_to(PROJECT))]=sha(p)
        for rel,digest in {**files,old['checkpoint']:old['sha256']}.items():
            assert sha(PROJECT/rel)==digest,rel
            if rel.endswith('.py'):compile((PROJECT/rel).read_text(),rel,'exec')
        new=dict(old,steps=400,inputs=inputs,files=files,matched_origin=[95498,idx],retry_of=None)
        assert all(new[k]==old[k] for k in old if k not in ('steps','inputs','files'))
        rows.append(new)
    test_wire()
    if write:emit(ROOT/'plan.json',rows)
    assert rows==json.loads((ROOT/'plan.json').read_text())
    print('Verified matched measured V4 closure, 400 ticks, prior job 95498 cases',CASES,'private recording',ROOT,flush=True)
def difference(a,b):
    return float(np.abs(a.astype(np.float64)-b.astype(np.float64)).max())
def compare(old,new):
    for folder in (old,new):
        summary=json.loads((folder/'summary.json').read_text())
        assert summary['readback']['passed'] and summary['assisted'] and summary['issued_equals_prefix']
        assert all(sha(folder/k)==v for k,v in summary['hashes'].items())
    with np.load(old/'physical.npz',allow_pickle=False) as left,np.load(new/'physical.npz',allow_pickle=False) as right:
        start=max(difference(left[k][0],right[k][0]) for k in left if k.startswith(('articulation/','rigid_object/')) or k in ('joint_pos','joint_vel','gripper_pos','eef_pos','eef_quat'))
        n=min(len(left['issued']),len(right['issued']))
        k='articulation/Chamber001_01/joint_position'
        l=left[k][:n+1,0];r=right[k][:n+1,0]
        hinge_gap=np.rad2deg(abs(l-r))
        issued=difference(left['issued'][:4],right['issued'][:4])
        action_error=difference(left['issued'][:n],right['issued'][:n])
    with np.load(old/'rgb.npz',allow_pickle=False) as left,np.load(new/'rgb.npz',allow_pickle=False) as right:
        rgb={k:round(float(np.mean(abs(left[k][0].astype(float)-right[k][0]))),4) for k in left if k.endswith('_rgb')}
    return dict(matched_original=str(old),common_ticks=n,initial_measured_max_abs=start,initial_rgb_mae=rgb,
          first_prefix_command_max_abs=issued,all_common_commands_max_abs=action_error,
          max_hinge_trajectory_gap_deg=float(hinge_gap.max()),end_common_hinge_degrees=[float(np.rad2deg(x[-1])) for x in (l,r)],
          original_and_repeat_commands_identical=action_error==0)
if __name__=='__main__':
    if sys.argv[1:] in (['--plan'],['--check']):check(sys.argv[1]=='--plan')
    elif len(sys.argv)==1:
        assert os.environ['ECM_EXPERIMENT']==ROOT.name
        i=int(os.environ['SLURM_ARRAY_TASK_ID'])
        worker()
        folder=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
        result=compare(BASE/'95498'/str(CASES[i]),folder)
        emit(folder/'repeat.json',result)
        print('Post-run measurements against shorter case',result,flush=True)
    else:raise ValueError('Use --plan, --check or a scheduled worker')


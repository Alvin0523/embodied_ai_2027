"""Offline preparation of two independent assisted probes. No raw development records are used at inference."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from night_generalist_isolated import PROJECT,CODE,TRACK,ENTRY,sha,emit,test_wire,folder_root
ROOT=folder_root('night-generalist-handoff-v6-dev601')
BASE=folder_root('night-generalist-handoff-v6-forecast')
SRC=PROJECT/'out/recheck/generalist-dev-original/601'
STARTS=((1076,'sponge',880),(1416,'carry',360))
def validate():
    import torch
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    m=json.loads((SRC/'source.json').read_text())
    with open(PROJECT/'out/anchor-check/manifest.csv')as f:
        row,=[z for z in csv.DictReader(f) if z['episode']=='601' and z['split']=='dev']
    assert m['split']=='dev' and m['episode']==601 and m['frames']==int(row['frames'])==4348
    assert m['action_hash']==row['action_hash'] and m['revision']==(PROJECT/'pilot/revision').read_text().strip()
    assert sha(SRC/'galbot_success.hdf5')==m['files']['galbot_success.hdf5']['sha256']
    with h5py.File(SRC/'galbot_success.hdf5','r') as f:
        d=f['data/demo_0']
        assert hashlib.sha256(d['actions'][:m['frames']].tobytes()).hexdigest()==m['action_hash']
        assert np.array_equal(d['obs/actions'][1:m['frames']+1],d['actions'][:m['frames']])
    return m
def prep(write):
    from generalist_demo_late_handoff import prepare
    from generalist_demo_late_prepare import SOURCES
    from generalist_demo_late_wire import sha
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
    from generalist_data import history,measure,context,LAGS
    from generalist_codec import accepted
    import pyarrow.parquet as pq
    import torch
    t=STARTS[0][0];dst=ROOT/'input'/f'601-{t}'
    if write:dst.mkdir(exist_ok=True,parents=True)
    meta=json.loads((PROJECT/'out/galbot-live/validated/601.json').read_text())
    assert meta['split']=='dev' and meta['frames']==4348
    with h5py.File(SRC/'galbot_success.hdf5','r') as f:
        d=f['data/demo_0'];s=d['states'];o=d['obs'];env=f['data'].attrs['env_args']
        cfg=json.loads(env)
        assert cfg['scene_backend']==cfg['task_backend']=='local'
        assert cfg['sim_args']['dt']*cfg['sim_args']['decimation']==.02
        assert cfg['scene_name'].endswith('/scene04_1.usd') and cfg['seed']==0
        assert cfg['robot_name']=='Galbot-Mobile' and cfg['task_name']=='ChamberServiceTask'
        state={}
        def visit(k,node):
            if isinstance(node,h5py.Dataset):state[k]=node[t-1:t]
        s.visititems(visit)
        assert len(state)==16 and all(x.shape[0]==1 and x.dtype==np.float32 and np.isfinite(x).all() for x in state.values())
        q=o['joint_pos'][t-64:t+1];past=o['actions'][t-64:t+1]
        assert np.array_equal(past,d['actions'][t-65:t])
        assert np.array_equal(s['articulation/robot/joint_position'][t-65:t]-np.array(JOINT_DEFAULT_POS,np.float32),q)
        assert np.array_equal(s['articulation/robot/joint_velocity'][t-1],o['joint_vel'][t])
        grip=s['articulation/robot/joint_position'][t-1,[65,69]]
        assert (past[-16:,14:16]>0).all() and np.max(abs(grip))<.01
        table=pq.read_table(next((Path(meta['path'])/'data').rglob('*.parquet')),columns=['action','observation.state'])
        assert np.array_equal(np.stack(table.column(0).slice(t-65,65).to_numpy()).astype('f'),past)
        assert np.array_equal(np.stack(table.column(1).slice(t-64,65).to_numpy()).astype('f'),q)
        feedback=accepted(torch.from_numpy(past)).numpy()
        hist=dict(joints=q[:-1:4],base=feedback[:-1:4,16:],prior=feedback[-1])
        measured=measure(torch.from_numpy(q[::4].copy()),torch.from_numpy(feedback[::4,16:].copy()))
        causal=context(measured[None,[16]+[16-k//4 for k in LAGS]])
        check=history(torch.from_numpy(np.vstack((q[0],q))),torch.from_numpy(past),torch.tensor([65]))
        torch.testing.assert_close(causal,check,rtol=0,atol=0)
        ref=dict(q=q[-1],v=o['joint_vel'][t],grip=grip,eef=o['eef_pos'][t],quat=o['eef_quat'][t],part=s['rigid_object/Chamber002/root_pose'][25,:3])
        if write:
            with h5py.File(dst/'snapshot.tmp','w') as out:
                out.attrs['format_version']=1
                g=out.create_group('data');g.attrs['env_args']=env;g.attrs['total']=1
                demo=g.create_group('demo_0');demo.attrs['num_samples']=1
                group=demo.create_group('initial_state')
                for key,arr in state.items():group.create_dataset(key,data=arr)
            (dst/'snapshot.tmp').replace(dst/'snapshot.hdf5')
            np.savez(dst/'history.npz',**hist);np.savez(dst/'audit.npz',**ref)
        with h5py.File(dst/'snapshot.hdf5','r')as out:
            assert set(out['data/demo_0'])=={'initial_state'} and out['data'].attrs['env_args']==env
            for k,v in state.items():assert np.array_equal(out['data/demo_0/initial_state/'+k][()],v)
        for name,expected in [('history',hist),('audit',ref)]:
            with np.load(dst/(name+'.npz'),allow_pickle=False) as z:
                assert set(z.files)==set(expected)
                for k in expected:assert np.array_equal(z[k],expected[k]) and np.isfinite(z[k]).all()
        record=dict(split='dev',episode=601,offset=0,observation=t,state=t-1,last_accepted=t-1,
            prior_observations=list(range(t-64,t,4)),media_index=t,gripper_indices=[65,69],source_sha=sha(SRC/'source.json'),
            files={k:sha(dst/k)for k in ('history.npz','audit.npz','snapshot.hdf5')})
        if write:emit(dst/'source.json',record)
        assert json.loads((dst/'source.json').read_text())==record
    # Process-local offline registry only. The private worker never loads this module.
    SOURCES[601]=('dev',0,str((SRC/'galbot_success.hdf5').relative_to(PROJECT)))
    try:prepare(ROOT,601,STARTS[1][0],'carry',write)
    finally:SOURCES.pop(601)
def main(write):
    assert __debug__ and (BASE/'job.id').read_text().strip()=='95744'
    if write:assert not (ROOT/'job.id').exists()
    validate();prep(write)
    dispatch=json.loads((BASE/'dispatch.json').read_text())
    assert sha(BASE/'plan.json')==dispatch['plan_hash']
    assert sha(CODE/'night_generalist_handoff.py')==dispatch['entry_hash']
    a=json.loads((BASE/'plan.json').read_text())[0]
    assert a['variant']=='forecast-grounded-2519' and a['checkpoint'].startswith('out/recheck/night-generalist-spatial/95432/0/')
    assert a['assisted'] and not a['official'] and a['prefix']==4 and a['rate']==50
    files=dict(a['files'])
    for path in (Path(__file__).resolve(),ENTRY,CODE/'night_generalist_dev601.py',CODE/'night_generalist_isolated.py',
                 CODE/'night_generalist_handoff.py',CODE/'generalist_demo_late_audit.py',BASE/'plan.json',BASE/'dispatch.json'):
        files[str(path.relative_to(PROJECT))]=sha(path)
    for rel,digest in {**files,a['checkpoint']:a['sha256']}.items():
        assert sha(PROJECT/rel)==digest,rel
        if rel.endswith('.py'):compile((PROJECT/rel).read_text(),rel,'exec')
    rows=[]
    for t,probe,n in STARTS:
        dst=ROOT/'input'/f'601-{t}'
        inputs={str((dst/f).relative_to(PROJECT)):sha(dst/f)for f in ['snapshot.hdf5','audit.npz','history.npz','source.json']}
        row=dict(a,name=f"601-{probe}-{a['variant']}-{a['sha256'][:7]}",episode=601,start=t,probe=probe,steps=n,inputs=inputs,files=files,retry_of=None)
        assert row['split']=='dev'
        rows.append(row)
    test_wire()
    if write:emit(ROOT/'plan.json',rows)
    assert rows==json.loads((ROOT/'plan.json').read_text())
    print('Verified',ROOT,STARTS,flush=True)
if __name__=='__main__':
    assert sys.argv[1:]in (['--plan'],['--check'])
    main(sys.argv[1]=='--plan')


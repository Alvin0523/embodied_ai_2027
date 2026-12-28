"""Independent, causal snapshot preparation for the carry and lid closure probes."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_prepare import SOURCES
from generalist_demo_late_wire import PROJECT,TRACK,sha,emit

STARTS=((541,1320,'carry',360),(541,4592,'closure',180),(1,952,'carry',360),(1,4296,'closure',180))
def capsule(root,ep,t):return root/'input'/f'{ep:03d}-{t}'

def prepare(root,ep,t,probe,write):
    import torch
    from generalist_codec import accepted
    from generalist_data import history,measure,context,LAGS
    import pyarrow.parquet as pq
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS,JOINT_NAMES
    split,offset,src=SOURCES[ep]
    with open(PROJECT/'out/anchor-check/manifest.csv') as f:
        row,=[r for r in csv.DictReader(f) if int(r['episode'])==ep]
    assert row['split']==split and (t-offset)%4==0 and t-64>offset
    dst=capsule(root,ep,t)
    if write:dst.mkdir(parents=True,exist_ok=True)
    with h5py.File(PROJECT/src,'r') as f:
        assert f.attrs['format_version']==1 and list(f['data'])==['demo_0']
        d=f['data/demo_0'];s=d['states'];o=d['obs']
        env=f['data'].attrs['env_args']
        cfg=json.loads(env)
        assert cfg['scene_backend']==cfg['task_backend']=='local'
        assert cfg['sim_args']['dt']*cfg['sim_args']['decimation']==.02
        assert cfg['scene_name'].endswith('/scene04_1.usd') and cfg['seed']==0
        assert cfg['robot_name']=='Galbot-Mobile' and cfg['task_name']=='ChamberServiceTask'
        state={}
        def take(k,node):
            if isinstance(node,h5py.Dataset):state[k]=node[t-1:t]
        s.visititems(take)
        assert len(state)==16 and all(x.shape[0]==1 and x.dtype==np.float32 and np.isfinite(x).all() for x in state.values())
        q=o['joint_pos'][t-64:t+1]
        past=o['actions'][t-64:t+1]
        assert np.array_equal(past,d['actions'][t-65:t])
        assert np.array_equal(s['articulation/robot/joint_position'][t-65:t]-np.array(JOINT_DEFAULT_POS,np.float32),q)
        assert np.array_equal(s['articulation/robot/joint_velocity'][t-1],o['joint_vel'][t])
        ids=[JOINT_NAMES.index(k+'_gripper_joint') for k in ('left','right')]
        assert ids==[65,69]
        # Raw archive gripper_pos does not represent left/right driven joints. Evaluate
        # using the same pair of joint names as the current simulator observation API.
        grip=s['articulation/robot/joint_position'][t-1,ids]
        target=s['rigid_object/Chamber002/root_pose'][25,:3]
        lid=s['articulation/Chamber001_01/joint_position'][t-1,0]
        assert abs(lid)>.6
        if probe=='carry':
            pos=s['rigid_object/spongebody/root_pose'][t-13:t,:3]
            wrist=o['eef_pos'][t-12:t+1,1]
            local=Rotation.from_quat(o['eef_quat'][t-12:t+1,1]).inv().apply(pos-wrist)
            drift=np.max(np.linalg.norm(local-local[-1],axis=1))
            assert (past[-13:,15]<0).all() and .5<=grip[1]<=1.67
            assert drift<.001 and pos[-1,2]>1.15 and pos[-1,0]>target[0]+.344
            evidence=dict(drift_past_12_mm=float(drift*1000),sponge_xyz=pos[-1].tolist())
        else:
            assert probe=='closure' and (past[-50:,14:16]>=0).all() and max(abs(grip))<.01
            pos=s['rigid_object/Chamber002_01/root_pose'][t-50:t,:3]
            v=s['rigid_object/Chamber002_01/root_velocity'][t-50:t,:3]
            max_error=np.linalg.norm(pos-target,axis=1).max()
            speed=np.linalg.norm(v,axis=1).max()
            assert max_error<.05 and speed<.05
            evidence=dict(previous_second_max_error_mm=float(max_error*1000),previous_second_max_speed=float(speed))
        meta=json.loads((PROJECT/f'out/galbot-live/validated/{ep:03d}.json').read_text())
        assert meta['split']==split
        table=pq.read_table(next((Path(meta['path'])/'data').rglob('*.parquet')),columns=['action','observation.state'])
        ix=t-offset
        assert np.array_equal(np.stack(table.column(0).slice(ix-65,65).to_numpy()).astype('f'),past)
        assert np.array_equal(np.stack(table.column(1).slice(ix-64,65).to_numpy()).astype('f'),q)
        feedback=accepted(torch.from_numpy(past)).numpy()
        hist=dict(joints=q[:-1:4],base=feedback[:-1:4,16:],prior=feedback[-1])
        measured=measure(torch.from_numpy(q[::4].copy()),torch.from_numpy(feedback[::4,16:].copy()))
        test_context=context(measured[None,[16]+[16-k//4 for k in LAGS]])
        expected=history(torch.from_numpy(np.vstack((q[0],q))),torch.from_numpy(past),torch.tensor([65]))
        torch.testing.assert_close(test_context,expected,rtol=0,atol=0)
        ref=dict(q=q[-1],v=o['joint_vel'][t],grip=grip,eef=o['eef_pos'][t],quat=o['eef_quat'][t],part=target)
        if write:
            with h5py.File(dst/'snapshot.tmp','w') as out:
                out.attrs['format_version']=1
                g=out.create_group('data');g.attrs['env_args']=env;g.attrs['total']=1
                demo=g.create_group('demo_0');demo.attrs['num_samples']=1
                a=demo.create_group('initial_state')
                for key,arr in state.items():a.create_dataset(key,data=arr)
            (dst/'snapshot.tmp').replace(dst/'snapshot.hdf5')
            np.savez(dst/'history.npz',**hist);np.savez(dst/'audit.npz',**ref)
        with h5py.File(dst/'snapshot.hdf5','r') as r:
            assert r['data'].attrs['env_args']==env and set(r['data/demo_0'])=={'initial_state'}
            data=r['data/demo_0/initial_state']
            keys=[]
            data.visititems(lambda k,v:keys.append(k) if isinstance(v,h5py.Dataset) else None)
            assert set(keys)==set(state)
            for k,v in state.items():assert np.array_equal(data[k][()],v)
        for fname,payload in [('history',hist),('audit',ref)]:
            with np.load(dst/(fname+'.npz'),allow_pickle=False) as a:
                assert set(a.files)==set(payload)
                for k,v in payload.items():assert np.array_equal(a[k],v) and np.isfinite(v).all()
        record=dict(split=split,episode=ep,source=src,manifest_hash=row['action_hash'],offset=offset,
            observation=t,state=t-1,last_accepted=t-1,prior_observations=list(range(t-64,t,4)),
            original_full_scene=cfg.get('enable_full_local_scene'),media_index=ix,
            gripper_indices=ids,start_evidence=evidence,
            files={x:sha(dst/x) for x in ('history.npz','snapshot.hdf5','audit.npz')})
        if write:emit(dst/'source.json',record)
        assert json.loads((dst/'source.json').read_text())==record
    print('Verified',split,ep,t,probe,evidence,flush=True)


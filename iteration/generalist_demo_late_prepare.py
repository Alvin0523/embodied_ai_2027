"""Immutable single-state capsules. Only --plan and --check can read the demonstration."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from generalist_demo_late_wire import ROOT,PROJECT,TRACK,emit,sha

SOURCES={1:('train',8,'pilot/original1/galbot_success.hdf5'),
         541:('dev',0,'out/recheck/generalist-dev-original/541/galbot_success.hdf5')}
# Raw observation t, not the encoded video index. No object is grasped at any start.
STARTS=((541,1200,'sponge',880),(541,4048,'replacement',780),
        (1,816,'sponge',880),(1,3660,'replacement',780))

def capsule(ep,t):return ROOT/'input'/f'{ep:03d}-{t}'
def prepare(ep,t,write):
    import torch
    from generalist_codec import accepted
    from generalist_data import history,measure,context,LAGS
    sys.path.extend([str(TRACK),str(TRACK/'.venv/lib/python3.12/site-packages')])
    import h5py
    from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
    split,offset,src=SOURCES[ep]
    with open(PROJECT/'out/anchor-check/manifest.csv') as f:
        row,=[r for r in csv.DictReader(f) if int(r['episode'])==ep]
    assert row['split']==split and t%4==0 and t-64>offset
    dst=capsule(ep,t)
    if write:dst.mkdir(parents=True,exist_ok=True)
    # Read only the causal slice, plus the settled part pose for the offline audit.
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
        # Only these 65 measured entries and their PRECEDING commands can form the initial context.
        q=o['joint_pos'][t-64:t+1]
        past=o['actions'][t-64:t+1]
        assert np.array_equal(past,d['actions'][t-65:t])
        assert np.array_equal(s['articulation/robot/joint_position'][t-65:t]-np.array(JOINT_DEFAULT_POS,np.float32),q)
        assert np.array_equal(s['articulation/robot/joint_velocity'][t-1],o['joint_vel'][t])
        assert past[-1,15]>0 and o['gripper_pos'][t,1]<.002
        # Cross-source verification uses the same cached training/dev rows that
        # were used to compute model inputs. No future commands enter the capsule.
        import pyarrow.parquet as pq
        meta=json.loads((PROJECT/f'out/galbot-live/validated/{ep:03d}.json').read_text())
        assert meta['split']==split
        table=pq.read_table(next((Path(meta['path'])/'data').rglob('*.parquet')),columns=['action','observation.state'])
        ix=t-offset
        assert np.array_equal(np.stack(table.column(0).slice(ix-65,65).to_numpy()).astype('f'),past)
        assert np.array_equal(np.stack(table.column(1).slice(ix-64,65).to_numpy()).astype('f'),q)
        feedback=accepted(torch.from_numpy(past)).numpy()
        # Store only past observed base velocities, past joints, and one prior accepted 19-D command.
        hist=dict(joints=q[:-1:4],base=feedback[:-1:4,16:],prior=feedback[-1])
        test_history=measure(torch.from_numpy(q[::4].copy()),torch.from_numpy(feedback[::4,16:].copy()))
        test_context=context(test_history[None,[16]+[16-k//4 for k in LAGS]])
        # t-64 needs its own preceding command, so add a row for that command.
        expected=history(torch.from_numpy(np.vstack((q[0],q))),torch.from_numpy(past),torch.tensor([65]))
        torch.testing.assert_close(test_context,expected,rtol=0,atol=0)
        ref=dict(q=q[-1],v=o['joint_vel'][t],grip=o['gripper_pos'][t],
                 eef=o['eef_pos'][t],quat=o['eef_quat'][t],part=s['rigid_object/Chamber002/root_pose'][25,:3])
        if write:
            with h5py.File(dst/'snapshot.tmp','w') as out:
                out.attrs['format_version']=1
                g=out.create_group('data');g.attrs['env_args']=env;g.attrs['total']=1
                demo=g.create_group('demo_0');demo.attrs['num_samples']=1
                a=demo.create_group('initial_state')
                for key,arr in state.items():a.create_dataset(key,data=arr)
            (dst/'snapshot.tmp').replace(dst/'snapshot.hdf5')
            np.savez(dst/'history.npz',**hist)
            np.savez(dst/'audit.npz',**ref)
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
            files={x:sha(dst/x) for x in ('history.npz','snapshot.hdf5','audit.npz')})
        if write:emit(dst/'source.json',record)
        assert json.loads((dst/'source.json').read_text())==record
    print('Verified one-time state, causal context, accepted prior',split,ep,t,'media',ix,flush=True)


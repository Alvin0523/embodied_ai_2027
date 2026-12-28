"""Read-only train 067 reset alignment. No action replay, policy or simulator.
A success here proves recorded values agree, not that a new PhysX reset is identical.
"""
from pathlib import Path
import sys,av,numpy as np,torch,hashlib
from scipy.spatial.transform import Rotation
from generalist_audit import BASE,D,read,write,digest,memory
from generalist_audit_v2 import digest_file
from generalist_trajectory_data import files,load as cached,T
from generalist_data import manifest,J
from generalist_codec import accepted,encode,decode
sys.path.append('ecm2027_sim_track')
from generalist_codec_audit import normstats
from generalist_approach import read_first
from geometry import defaults,fk
from ground_data import CAMS,load
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
ORIG=BASE/'generalist-train-original/67/galbot_success.hdf5'
SNAP='8cb6ae4b5e839ace6570ab34a68ec24757b6e1c213722340aa0e8bad36009809'
def verified():
    row=next(r for r in manifest() if r['episode']=='67')
    assert row['split']=='train' and row['batch']=='2'
    entry=read(ORIG.parent/'source.json')
    assert entry['split']=='train'and entry['action_hash']==row['action_hash']
    assert digest_file(ORIG)==SNAP==entry['files'][ORIG.name]['sha256']
    path,a,q=load(67)
    assert len(a)==len(q)==entry['frames']==7565 and digest(a)==entry['action_hash']
    assert not q[0].any()
    return row,path,a,q
def physics(a,q):
    with h5py.File(ORIG)as f:
        d=f['data/demo_0']
        assert d.attrs['success']and int(d.attrs['num_samples'])==len(a)+1
        assert np.array_equal(d['actions'][:-1],a)and np.array_equal(d['obs/joint_pos'][:-1],q)
        prior=d['obs/actions'][()]
        assert not prior[0].any()and np.array_equal(prior[1:],a)
        assert np.array_equal(prior[1:],d['actions'][:-1])
        def trajectory(k):
            return np.concatenate((d['initial_state/'+k][()],d['states/'+k][()]))
        joint=trajectory('articulation/robot/joint_position')
        qd=trajectory('articulation/robot/joint_velocity')
        assert np.array_equal(joint[0],np.array(defaults,dtype='f'))
        assert np.array_equal(joint[:-1]-joint[0],d['obs/joint_pos'][()])
        assert np.array_equal(qd[:-1],d['obs/joint_vel'][()])
        assert not qd[0].any()
        old_g=d['obs/gripper_pos'][:-1]
        assert np.array_equal(old_g,q[:,[76,75]]*[1,-1])
        gerr=abs(old_g-q[:,[65,69]])
        gripper=dict(recorded='q76 and -q75',live='q65 and q69',max_difference=gerr.max(0).tolist(),median_difference=np.median(gerr,0).tolist(),scope='Legacy sensor label differs. Both training and inference use q77 instead.')
        trace={}
        def check(k,v):
            if not isinstance(v,h5py.Dataset):return
            x=trajectory(k)
            trace[k]=dict(shape=list(x[0].shape),initial_sha=digest(x[0]),first_4_post_step_sha=[digest(x[i])for i in range(1,5)],
                max_change_first=float(abs(x[1]-x[0]).max()),max_change_fourth=float(abs(x[4]-x[0]).max()))
            if k.endswith('root_pose'):trace[k]['reset_xyzw']=x[0].tolist()
        d['initial_state'].visititems(check)
        assert len(trace)==16
        channels={}
        for k,g in d['joint_targets'].items():
            assert g.shape==(7566,4*77)
            channels[k]=dict(shape=list(g.shape),first_4_substep_sha=[digest(x) for x in g[0].reshape(4,77)])
        pose=trajectory('articulation/robot/root_pose')
        raw=d['obs/eef_pos'][:-1]
        mat=Rotation.from_quat(pose[:-2,3:]).as_matrix()
        relative=(raw-pose[:-2,None,:3])@mat
        ee=fk(torch.from_numpy(q))[:,0].numpy()
        p=ee[:,:,:3,3]
        delta=np.linalg.norm(p-relative,axis=-1)
        assert delta.max()<1e-5
        e_rot=Rotation.from_quat(d['obs/eef_quat'][:-1].reshape(-1,4)).as_matrix().reshape(len(q),2,3,3)
        ori=mat[:,None].transpose(0,1,3,2)@e_rot@np.diag([1.,-1.,-1.])
        assert abs(ori-ee[:,:,:3,:3]).max()<1e-5
        desired=Rotation.from_quat(a[:,:14].reshape(-1,7)[:,3:]).as_matrix().reshape(len(a),2,3,3)
        def deg(x,y):
            delta=x.swapaxes(-1,-2)@y
            return np.rad2deg(Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude().reshape(len(delta),2))
        F=ee[:,:,:3,:3]
        raw_R=mat[:,None].transpose(0,1,3,2)@e_rot
        def err_summary(x):
            return dict(first=x[0].tolist(),p50_95_100=np.percentile(x,[50,95,100],axis=0).tolist())
        rotations=dict(fk_to_action_deg=err_summary(deg(F,desired)),fk_to_previous_deg=err_summary(deg(F[1:],desired[:-1])),
            raw_sensor_to_action_deg=err_summary(deg(raw_R,desired)),raw_sensor_to_fk_deg=err_summary(deg(raw_R,F)),
            corrected_sensor_to_fk_deg=err_summary(deg(ori,F)),initial_fk=F[0].tolist(),initial_target=desired[0].tolist())
        opening=-trajectory('articulation/Chamber001_01/joint_position')[:,0]
        movement=(p-p[:1])
        def first(flag):
            idx=np.flatnonzero(flag)
            return int(idx[0])if len(idx)else None
        trajectory_start=dict(first_base_request=first((a[:,16:]!=0).any(-1)),
             first_hinge_over_1degree=first(opening>np.pi/180),
             first_grips=[first(a[:,i]<0)for i in (14,15)],
             initial_xyz_target_minus_fk_mm=((a[0,[0,1,2,7,8,9]].reshape(2,3)-p[0])*1000).tolist(),
             first_observed_motion_mm=(movement[1]*1000).tolist(),
             q1_minus_q0_max=float(abs(q[1]-q[0]).max()),hdf5_action0_sha=digest(a[0]),
             first_4_actions_sha=digest(a[:4]),first_16_actions_sha=digest(a[:16]),initial_context_only=True)
        return dict(rotations=rotations,gripper=gripper,all_initial_state=trace,substeps=channels,relative_q_shift=0,observation_previous_action_shift=-1,
              retained_rows=len(q),dropped_terminal=1,max_FK_error_metres=float(delta.max()),max_rotation_entry_error=float(abs(ori-ee[:,:,:3,:3]).max()),expert=trajectory_start)
def cache(row,a,q):
    prev=accepted(torch.from_numpy(np.vstack([np.zeros_like(a[:1]),a[:-1]]))).numpy()
    assert not prev[0].any()
    all_history=memory(dict(q=q,tick=np.arange(len(q)),prev=prev))
    track=cached(T/'train/067.pt')
    assert np.array_equal(track['feedback'][:len(prev)].numpy(),prev)
    norm=normstats()
    lo,hi=[torch.as_tensor(norm['observation.state.'+s],dtype=torch.float32) for s in ('min','max')]
    state=torch.where(lo==hi,0,2*(torch.from_numpy(q)-lo)/(hi-lo)-1).clamp(-1,1)
    rows=[];streams={}
    for _,image,data,name in files([row],['edges','approach','dense']):
        x=cached(image);d=cached(data);ix=d['ix']
        assert torch.equal(ix,x['ix'])and not d['dev'].any()and(d['episode']==67).all()
        assert not set(ix.tolist()).intersection(rows)
        rows+=ix.tolist()
        assert np.array_equal(x['raw'].numpy(),q[ix.numpy()])
        targets=torch.from_numpy(a[ix.numpy()[:,None]+np.arange(16)])
        assert torch.equal(x['y'],targets)
        encoded=encode(targets)
        assert (encoded-d['target']).abs().max()<1e-6
        assert (encoded-encode(decode(encoded))).abs().max()<1e-6
        context_error=float(abs(d['context'].numpy()-all_history[ix.numpy()]).max())
        assert context_error<1.e-5
        assert not x['state'][:,77:].count_nonzero()
        state_error=float(abs(state[ix]-x['state'][:,:77]).max())
        assert state_error<1.e-6
        im=x['image']
        assert (im.sum(1)==192).all()and (im[0]==im).all()
        ids=torch.where(im[0])[0].reshape(3,64)
        assert (ids.diff(dim=1)==1).all()
        streams[name]=dict(windows=len(ix),first=int(ix.min()),last=int(ix.max()),
             maximum_state_gap=state_error,maximum_history_gap=context_error,token_groups=ids[:,[0,63]].tolist())
        if name=='original':
            assert ix[0]==0 and torch.equal(x['prev'][0],targets[0,0])
            streams[name]['legacy_prev_equals_first_label_but_unused']=True
    points=np.arange(0,1200,4)
    valid=np.isin(points,rows)
    assert valid[:41].all()
    return dict(queries=len(rows),views=streams,all_queries_match=True,first_uncached_request=int(points[~valid][0])if not valid.all()else None,
         control_prefix_4_covered_first_1200=int(valid.sum()),measured_feedback_zero=not prev[0].any(),
         feedback0_sha=digest(prev[0]),history0_sha=digest(all_history[0]))
def images(path):
    report={}
    src=J.parent/'frames/067.npz'
    with np.load(src,allow_pickle=False)as z:ix=z['ix'][:14]
    for cam in CAMS:
        expected=read_first(src,cam,len(ix))
        loc=next((path/'videos'/('observation.images.'+cam)).rglob('*.mp4'))
        seen=[];rgb={}
        with av.open(str(loc))as video:
            st=video.streams.video[0];st.thread_count=1
            assert abs(float(st.average_rate)-30)<.001
            for i,v in enumerate(video.decode(video=0)):
                assert abs(float(v.pts*st.time_base)*30-i)<.1
                if i in ix:
                    assert np.array_equal(v.to_ndarray(format='rgb24'),expected[len(seen)])
                    seen.append(i)
                if i in (0,1,2,3,4,8,12,16,32,64,120,160):
                    y=v.to_ndarray(format='rgb24')
                    rgb[str(i)]=dict(sha=digest(y),mean=float(y.mean()),std=float(y.std()))
                if i==160:break
        assert seen==ix.tolist()
        report[cam]=dict(path=str(loc),checked_training_rgb=seen,frame_sha256=rgb)
    ready=read(BASE/'night-generalist-approach/train/ready/067.json')
    assert ready['rgb_witness_match']and ready['witness_indices']==[0,12]
    return dict(views=report,prior_cpu_vs_cached_cosine=read(BASE/'generalist-codec/domain-native.json')['checks']['67'],
            independent_approach_witnesses=ready['image_tokens_cosine'])
def main():
    torch.set_num_threads(1)
    row,path,a,q=verified()
    data=dict(episode=67,split='train',recording=str(ORIG),sha256=SNAP,path=str(path),
        timing='50 control rows/s with 4 physics substeps, media PTS 30 fps. Use integer row alignment. Initial state is before action 0. states[t] follows action t.',
        limits='HDF5 has no camera RGB, actuator or contact warm-start caches. RGB comparisons use lossy LeRobot material and do not establish fresh renderer identity. Teacher-forced action matching does not imply physical execution.',
        physics=physics(a,q),cache=cache(row,a,q),images=images(path))
    write('reset-067.json',data)
    print('Verified',data['physics']['expert'],data['cache']['queries'],data['cache']['first_uncached_request'])
if __name__=='__main__':main()

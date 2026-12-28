"""Prepare read-only, single-train-episode input for offline observation rendering."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import h5py
from scipy.spatial.transform import Rotation
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS, OBSERVATION_SCHEMA

PROJECT=Path(__file__).resolve().parents[1]
SOURCE=PROJECT/'pilot/original1/galbot_success.hdf5'
ROOT=PROJECT/'out/recheck/generalist-render'
IN=ROOT/'input'
CAMS=tuple(x[0] for x in OBSERVATION_SCHEMA if x[0].endswith('_rgb'))
FRAMES=(0,8,24,28)
ROBOT='articulation/robot/'
POSE=ROBOT+'root_pose'
Q=ROBOT+'joint_position'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,default=lambda a:np.asarray(a).tolist(),indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def load_record():
    with open(PROJECT/'out/anchor-check/manifest.csv') as f:
        row,=[d for d in csv.DictReader(f) if d['episode']=='1']
    assert row['split']=='train' and row['batch']=='1'
    return row
def states_at(d,t):
    data={}
    src=d['states' if t else 'initial_state']
    def visit(k,node):
        if isinstance(node,h5py.Dataset):data[k]=node[t-1 if t else 0]
    src.visititems(visit)
    q=d['obs/joint_pos'][t]
    assert np.array_equal(data[Q]-np.asarray(JOINT_DEFAULT_POS,dtype='f'),q)
    if not t:assert not q.any()
    return data,q

def varied(source,delta):
    p=source.copy()
    p[:2]+=delta[:2]
    old=Rotation.from_quat(p[3:])
    rot=Rotation.from_euler('z',delta[2])*old
    p[3:]=rot.as_quat()
    return p
def check(root):
    r=Rotation.from_quat(root[:,3:])
    yaw=r.as_euler('xyz',degrees=True)[:,2]
    chosen=np.c_[root[:,:2],yaw]
    assert np.all(abs(chosen-[.40,-.85,90.])<=[.10001,.10001,10.001])
    return dict(min=chosen.min(0),max=chosen.max(0))
def prepare():
    row=load_record()
    IN.mkdir(parents=True,exist_ok=True)
    assert not (PROJECT/'out/recheck/night-generalist-render/job.id').exists()
    rng=np.random.default_rng(827459)
    # Stratification uses only the published nominal reset bounds, with no evaluation scenarios.
    levels=((np.stack([rng.permutation(32) for _ in range(3)],axis=1)+.5)/16.-1.)
    delta=levels*[.096,.096,np.deg2rad(9.6)]
    with h5py.File(SOURCE,'r') as f:
        assert f.attrs['format_version']==1 and list(f['data'])==['demo_0']
        d=f['data/demo_0'];cfg=json.loads(f['data'].attrs['env_args'])
        assert cfg['task_name']=='ChamberServiceTask' and cfg['robot_name']=='Galbot-Mobile'
        assert cfg['scene_backend']==cfg['task_backend']=='local' and cfg['seed']==0
        # A one-way identity check for the training source. No commands enter the render file.
        assert hashlib.sha256(d['actions'][8:8+int(row['frames'])].tobytes()).hexdigest()==row['action_hash']
        samples=[];ticks=[];kind=[];qs=[];nominal=[];refs={k:[] for k in CAMS}
        for i,t in enumerate(FRAMES):
            state,q=states_at(d,t)
            for name in CAMS:refs[name].append(d['obs/'+name][t])
            for j in range(10):
                item=dict(state)
                if 1<=j<=8:
                    # Sample in the absolute published support, retaining recorded root Z, roll and pitch.
                    target=delta[8*i+j-1]+[.40,-.85,np.pi/2]
                    orig=state[POSE]
                    shift=target-np.r_[orig[:2],Rotation.from_quat(orig[3:]).as_euler('xyz')[2]]
                    item[POSE]=varied(orig,shift)
                    assert np.allclose(item[POSE][:2],target[:2],atol=1.e-6)
                samples.append(item);ticks.append(t);qs.append(q)
                nominal.append(i*10)
                kind.append('nominal' if j==0 else 'repeat' if j==9 else 'perturbed')
        root=np.stack([s[POSE] for s in samples])
        limits=check(root)
        assert len(samples)==40 and len(np.unique(root[:,:2],axis=0))==36
        dest=IN/'states.hdf5'
        with h5py.File(IN/'states.tmp','w') as h:
            h.attrs['format_version']=1
            data=h.create_group('data');data.attrs['total']=len(samples)
            data.attrs['env_args']=f['data'].attrs['env_args']
            episode=data.create_group('demo_0')
            episode.attrs['num_samples']=len(samples)
            f.copy(d['initial_state'],episode,'initial_state')
            nodes=episode.create_group('states')
            for path in samples[0]:
                arr=np.stack([s[path] for s in samples])
                assert np.isfinite(arr).all()
                if path!=POSE:
                    assert np.array_equal(arr,arr[nominal])
                nodes.create_dataset(path,data=arr)
        (IN/'states.tmp').replace(dest)
    np.savez(IN/'reference.npz',**{k:np.stack(v) for k,v in refs.items()},requested_root_xyzw=root,
        q=np.stack(qs),source_observation=np.asarray(ticks),nominal_index=np.asarray(nominal),kind=np.asarray(kind))
    source=dict(split='train',episode=1,relative_path=str(SOURCE.relative_to(PROJECT)),action_hash=row['action_hash'],
          bytes=SOURCE.stat().st_size,mtime_ns=SOURCE.stat().st_mtime_ns,rows=len(samples),paired_variations=32,
          source_t=FRAMES,labels='offline world robot root XYZ plus XYZW and public joint_pos offsets',
          coordinate_limits_xy_yaw_deg=limits,seed_for_design=827459,kind=kind,
          cameras=CAMS,source_alignment='obs[0] = initial_state, obs[t] = states[t-1], verified for joints',
          original_environment_full_scene=cfg.get('enable_full_local_scene'),render_full_scene=True,
          sha256={name:sha(IN/name) for name in ('states.hdf5','reference.npz')})
    emit(IN/'source.json',source)
    verify()
def verify():
    source=json.loads((IN/'source.json').read_text())
    assert source['split']=='train' and source['episode']==1
    assert load_record()['action_hash']==source['action_hash']
    assert all(sha(IN/k)==v for k,v in source['sha256'].items())
    with np.load(IN/'reference.npz') as a,h5py.File(IN/'states.hdf5','r') as f,h5py.File(SOURCE,'r') as orig:
        d=f['data/demo_0'];src=orig['data/demo_0']
        assert set(d)=={'initial_state','states'} and d.attrs['num_samples']==40
        assert np.array_equal(a['requested_root_xyzw'],d['states/'+POSE][()])
        assert np.array_equal(a['q'],d['states/'+Q][()]-np.asarray(JOINT_DEFAULT_POS,dtype='f'))
        assert list(a['source_observation'][::10])==list(FRAMES)
        assert list(np.flatnonzero(a['kind']=='nominal'))==[0,10,20,30]
        for i,t in enumerate(FRAMES):
            state,q=states_at(src,t)
            for key,value in state.items():
                actual=d['states/'+key][i*10:i*10+10]
                if key==POSE:actual=actual[[0,9]]
                assert np.all(actual==value),key
            for name in CAMS:assert np.array_equal(a[name][i],src['obs/'+name][t])
        print('TRAIN 1 state-only input checked',check(a['requested_root_xyzw']),'paired variants',source['paired_variations'],flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--prepare'],['--check'])
    (prepare if sys.argv[1]=='--prepare' else verify)()

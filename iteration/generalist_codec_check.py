"""Independent CPU contracts for generalist codec, cache and serving parity.

Reads train examples only and 3 archived public development trajectories.
No policy model, checkpoint weights, scorer or action controller is run.
"""
from collections import deque
from pathlib import Path
from zipfile import ZipFile
import av
import numpy as np
import torch
from generalist_codec import (
    encode,decode,accepted,previous,mat,fk,wheel_coordinates,wheel_commands,
    CODE_DIM,HORIZON,CONTROL_HZ,MEDIA_HZ,
)
from generalist_codec_audit import train_rows,load,normstats,save
from geometry import defaults
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS,JOINT_NAMES,OBSERVATION_SCHEMA

FEATURES=Path('out/joint-pilot/features')
FRAMES=Path('out/joint-pilot/frames')
ARCHIVE=Path('out/recheck/evening')
RUNS=('extended/94294/1','extended/94294/3','cross/94231/1')

def peak(t):return float(t.abs().max())

def synthetic():
    gen=torch.Generator().manual_seed(305)
    u=torch.randn(40,HORIZON,20,generator=gen)
    u[:,:,3:7]=torch.nn.functional.normalize(u[:,:,3:7],dim=-1)
    u[:,:,10:14]=torch.nn.functional.normalize(u[:,:,10:14],dim=-1)
    # Preserve arbitrary gripper amplitudes, nonzero wheel null, 180-degree rotations.
    u[0,:,:].fill_(0.)
    u[0,:,3]=1.
    u[0,:,11]=-1.
    u[0,:,16:20]=torch.tensor([1.,1.,-1.,-1.])
    assert (wheel_coordinates(u[0,:,16:])==torch.tensor([0.,0.,0.,1.])).all()
    assert torch.equal(u,decode(encode(u,mode='raw20'),mode='raw20'))
    o=fk(torch.randn(40,77,generator=gen))
    errors={}
    for mode in ('absolute6','relative6'):
        z=encode(u,o,mode)
        p=decode(z,o,mode)
        assert z.shape==(40,HORIZON,CODE_DIM)
        assert (p[:,:,14:16]==u[:,:,14:16]).all()
        back=encode(p,o,mode)
        errors[mode]=peak(z-back)
        assert errors[mode]<3.e-6
        assert peak(p[:,:,16:]-u[:,:,16:])<2.e-6
    a=decode(torch.zeros(1,16,CODE_DIM))
    assert torch.isfinite(a).all() and (a[...,[6,13]]==1.).all()
    return dict(batch=40,horizon=16,max_code_error=errors,raw20='bitwise',null=1.)

def live(run):
    root=ARCHIVE/run
    with np.load(root/'trace.npz') as x:
        a=torch.from_numpy(x['cmd'])
    with np.load(root/'robot.npz') as x:
        q,p,r,g,prev=[torch.as_tensor(x[k],dtype=torch.float32) for k in ['q','p','r','g','prev']]
        stride=int(x['stride'])
    assert stride==4 and len(a)==len(q)*stride
    assert not prev[0].any() and torch.equal(previous(a,torch.arange(0,len(a),stride)),prev)
    assert torch.equal(q[:,[65,69]],g)
    assert torch.equal(torch.tensor(defaults),torch.tensor(JOINT_DEFAULT_POS))
    assert [JOINT_NAMES[i] for i in [65,69]]==['left_gripper_joint','right_gripper_joint']
    root_to_wrist=fk(q)[:,0]
    def infer(scale):
        world_to_base=(mat(r)*q.new_tensor(scale))@root_to_wrist[...,:3,:3].transpose(-1,-2)
        offset=p-(world_to_base@root_to_wrist[...,:3,3:4]).squeeze(-1)
        return dict(rotation=peak(world_to_base[:,0]-world_to_base[:,1]),metres=peak(offset[:,0]-offset[:,1]))
    correct=infer([1,-1,-1])
    incorrect=infer([1,1,1])
    assert max(correct.values())<4.e-6 and min(incorrect.values())>.5
    return dict(source=run,frames=len(a),observations=len(q),stride=stride,zero_reset=True,
                feedback_max_abs=0.,grip_max_abs=0.,fk_base_disagreement=correct,
                missing_axis_correction_control=incorrect)

def read_first(path,key,n):
    with ZipFile(path) as z, z.open(key+'.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and dtype==np.dtype('uint8') and n<=shape[0]
        sub=(n,)+shape[1:]
        return np.frombuffer(f.read(int(np.prod(sub))),dtype=dtype).reshape(sub)

def cameras(path,i,ix):
    report={}
    for name,dtype,shape in OBSERVATION_SCHEMA[:3]:
        raw=next((path/'videos'/('observation.images.'+name)).rglob('*.mp4'))
        cached=read_first(FRAMES/f'{i:03d}.npz',name,len(ix))
        assert cached.shape==(len(ix),)+shape
        n=0
        pts=0.
        with av.open(str(raw)) as src:
            stream=src.streams.video[0]
            stream.thread_count=1
            assert abs(float(stream.average_rate)-MEDIA_HZ)<.001
            for t,f in enumerate(src.decode(video=0)):
                if t!=ix[n]:continue
                pts=max(pts,abs(float(f.pts*stream.time_base)*MEDIA_HZ-t))
                assert np.array_equal(f.to_ndarray(format='rgb24'),cached[n])
                n+=1
                if n==len(ix):break
        assert n==len(ix) and pts<.01
        report[name]=dict(shape=list(shape),frames=n,max_pts_frames=pts,max_rgb_diff=0)
    return report

def sample(r,stats):
    assert r['split']=='train'
    i=int(r['episode'])
    path,a,q,_=load(r)
    d=torch.load(FEATURES/f'{i:03d}.pt',weights_only=True,mmap=True,map_location='cpu')
    a,q=torch.from_numpy(a),torch.from_numpy(q)
    ix=d['ix']
    assert (d['episode']==i).all() and ix[0]==0 and ix[-1]+HORIZON<=len(q)
    assert torch.equal(q[ix],d['raw'])
    assert torch.equal(a[ix[:,None]+torch.arange(HORIZON)],d['y'])
    assert torch.equal(d['prev'][1:],a[ix[1:]-1])
    assert torch.equal(d['prev'][0],a[0])
    assert not previous(a,ix[:1]).any()
    lo,hi=(torch.tensor(stats['observation.state.'+s],dtype=torch.float32) for s in ['min','max'])
    x=torch.where(lo==hi,0,2*(q[ix]-lo)/(hi-lo)-1).clamp(-1,1)
    gap=peak(x-d['state'][:,:77])
    assert gap<1.e-6 and peak(d['state'][:,77:])==0.
    assert d['state'].shape[1]==132
    assert d['vl'].shape==(len(ix),231,2048)
    assert (d['image'].sum(-1)==192).all()
    assert (d['image'][0]==d['image']).all()
    ids=torch.where(d['image'][0])[0]
    groups=ids.view(3,64)
    assert (groups.diff(dim=-1)==1).all()
    return dict(episode=i,batch=r['batch'],cache_windows=len(ix),state_max_diff=gap,zero_padding=True,
                task_visual_shape=list(d['vl'].shape[1:]),camera_tokens=groups[:,[0,-1]],
                y_raw_equal=True,legacy_reset_prev_is_future_action=True,
                cached_video_indices=ix[:3],video=cameras(path,i,ix[:3].tolist()))

def run():
    torch.set_num_threads(1)
    rows=train_rows()
    stats=normstats()
    checks=dict(synthetic=synthetic(),live=[live(r) for r in RUNS],train_examples=[])
    for batch in sorted(set(r['batch'] for r in rows)):
        r=next(r for r in rows if r['batch']==batch)
        record=sample(r,stats)
        checks['train_examples'].append(record)
        print('example',batch,record['episode'],record['cache_windows'],record['state_max_diff'],flush=True)
    checks['timing']=dict(controls_hz=CONTROL_HZ,media_hz=MEDIA_HZ,horizon_seconds=HORIZON/CONTROL_HZ,
                          prefix4_seconds=4/CONTROL_HZ)
    save('parity.json',checks)
    print('PASS',sum(x['observations'] for x in checks['live']),'live public observations',
          sum(x['cache_windows'] for x in checks['train_examples']),'training windows')
if __name__=='__main__':run()

"""Independent physical measurements. Invoked after Isaac exits and all actions are fixed."""
import json
import numpy as np
from generalist_demo_late_wire import ROOT,normalize,sha

def span(mask):
    a,b=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8))).reshape(-1,2).T
    if not len(a):return {'start':None,'longest_ticks':0,'end_ticks':0}
    return {'start':int(a[0]+1),'longest_ticks':int(max(b-a)),'end_ticks':int(b[-1]-a[-1]) if b[-1]==len(mask) else 0}
def displacement(motion):
    xyz=motion[:,:3]
    lift=xyz[1:,2]-xyz[0,2]
    return dict(start_xyz=xyz[0],end_xyz=xyz[-1],max_height_change_mm=1000*float(lift.max()),
        max_translation_mm=1000*float(np.linalg.norm(xyz[1:]-xyz[0],axis=1).max()),
        above_10mm=span(lift>=.01),above_100mm=span(lift>=.1))
def physical(d,ref):
    sponge=d['rigid_object/spongebody/root_pose']
    part=d['rigid_object/Chamber002_01/root_pose']
    original=d['rigid_object/Chamber002/root_pose']
    hinge=d['articulation/Chamber001_01/joint_position'][:,0]
    rate=d['articulation/Chamber001_01/joint_velocity'][1:,0]
    p=np.linalg.norm(part[1:,:3]-ref,axis=1)
    rel=sponge[1:,:3]-ref
    x,y,z=rel.T
    h=z+.183
    dist=np.column_stack([.344+x,.344-x,.347+y,.347-y,h])
    near=dist.min(1)
    has_contact=d['pair_contact'][1:]
    assert set(np.unique(has_contact))<={-1,0,1}
    faces=None
    if (has_contact>=0).all():
        touching=(has_contact==1)&(near>=-.01)&(h<=.3)&(near<=.08)
        faces={name:span(touching&(dist.argmin(1)==i)) for i,name in enumerate(('x-','x+','y-','y+','floor'))}
    cmd=d['issued'][:,15]<0
    transitions=np.flatnonzero(np.diff(cmd.astype(np.int8)))+1
    m=d['gripper_pos'][1:,1]
    return dict(sponge=displacement(sponge),replacement=displacement(part),removed=displacement(original),
      sensor_contact_nearest_face=faces,
      chamber_pair_contact_steps=int((has_contact==1).sum()) if faces is not None else None,
      replacement_target_xyz=ref,replacement_end_error_mm=1000*float(p[-1]),replacement_near_50mm=span(p<=.05),
      hinge_start_rad=float(hinge[0]),hinge_end_rad=float(hinge[-1]),hinge_min_abs_rad=float(abs(hinge[1:]).min()),
      hinge_near_zero_still=span((abs(hinge[1:])<.01)&(abs(rate)<.1)),
      right_close=span(cmd),right_command_switch_ticks=transitions.tolist(),
      measured_right_grip_range_rad=[float(m.min()),float(m.max())])
def report(folder,spec):
    import torch
    from generalist_codec import accepted,decode
    dst=ROOT/'input'/f"{spec['episode']:03d}-{spec['start']}"
    with np.load(folder/'physical.npz',allow_pickle=False) as f:d=dict(f)
    with np.load(folder/'trace.npz',allow_pickle=False) as f:trace=dict(f)
    with np.load(dst/'audit.npz',allow_pickle=False) as f:reference=dict(f)
    readback=json.loads((folder/'readback.json').read_text())
    assert readback['passed'] and readback['restorations']==1
    n=spec['steps']
    assert all(np.isfinite(v).all() and len(v)==(n if k in ('issued','normalized') else n+1) for k,v in d.items())
    assert np.array_equal(d['issued'],trace['chunks'][:,:4].reshape(n,20))
    assert np.array_equal(d['normalized'],np.stack([normalize(a) for a in d['issued']]))
    assert np.array_equal(trace['q'],d['joint_pos'][:-1:4])
    err=float(np.max(abs(d['actions'][1:]-accepted(torch.from_numpy(d['issued'])).numpy())))
    with np.load(dst/'history.npz',allow_pickle=False) as h:
        assert np.array_equal(trace['prior'][0],h['prior'])
    assert np.array_equal(trace['prior'][1:],d['actions'][4:-1:4])
    decoded=decode(torch.from_numpy(trace['code'])).numpy()
    decode_err=float(np.max(abs(decoded-trace['chunks'])))
    assert err<1e-5 and decode_err<1e-5
    return dict(kind='late',study='single restored state in isolated local physics',assisted=True,
        official=False,autonomous_from_reset=False,controller='continuous V4 GR00T after restoration',
        split=spec['split'],episode=spec['episode'],start=spec['start'],variant=spec['variant'],
        probe=spec['probe'],steps=n,rate=50,prefix=4,queries=n//4,first_prior='accepted command preceding snapshot',
        expert_steps_issued=0,post_start_restorations=0,readback=readback,accepted_error=err,
        max_decode_error=decode_err,issued_equals_prefix=True,checkpoint_sha256=spec['sha256'],
        caveats=['no actuator or contact-solver warm start','full local rendering with fresh RGB',
                 'physical displacements and contacts only, no stage credit'],
        physical=physical(d,reference['part']),
        hashes={k:sha(folder/k) for k in ('trace.npz','physical.npz','readback.json','rgb.npz')})


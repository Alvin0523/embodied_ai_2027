"""Post-run strict tests for retained carry, initial contact shock and closure."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_audit import span,physical
from generalist_demo_late_wire import normalize,sha
from generalist_demo_late_report import measures

def stability(d,target,probe):
    held=probe=='carry'
    xyz=d['rigid_object/spongebody/root_pose'][:,:3]
    local=Rotation.from_quat(d['eef_quat'][:,1]).inv().apply(xyz-d['eef_pos'][:,1])
    offset=np.linalg.norm(local[1:]-local[:1],axis=1)
    q=d['gripper_pos'][:,1]
    delta=np.abs(q[1:]-q[0])
    cmd_close=d['issued'][:,15]<0
    def first(mask):
        x=np.flatnonzero(mask)
        return int(x[0]+1) if len(x) else None
    # Immobilized and ballistic objects never demonstrate active transport.
    # The initial carry starts at height, so compare against actual table rest height
    # only for this independent co-motion diagnostic. No such value goes to the actor.
    table_height=d['rigid_object/Chamber002_01/root_pose'][0,2] if held else None
    post=measures(d,target,sponge_rest=table_height)
    pose_lost=(offset>.015)|(delta>.20)
    early=first(pose_lost[:12])
    release=first(~cmd_close)
    ambiguous=bool(held and early is not None and (release is None or release>early))
    if not held:
        # The replacement is already seated at reset and gains no placement
        # status from its pre-existing position. Verify it remains undisturbed.
        part=d['rigid_object/Chamber002_01/root_pose'][1:,:3]
        drift=np.linalg.norm(part-target,axis=1)
        stable=(drift<=.05)&(np.linalg.norm(d['rigid_object/Chamber002_01/root_velocity'][1:,:3],axis=1)<.05)
        return dict(probe=probe,initially_seated=True,part_final_stable=span(stable),
            closure_while_seated=bool(post['closed'] and span(stable)['end_ticks']>=50),
            closed=post['closed'],still_shut=post['still_shut'],hinge_degrees=post['hinge_degrees'],
            caches_restored=False,initial_hinge_motion_deg=float(np.rad2deg(abs(
              d['articulation/Chamber001_01/joint_position'][1,0]-d['articulation/Chamber001_01/joint_position'][0,0]))))
    x_cross=first(xyz[1:,0]<=target[0]+.344)
    return dict(probe=probe,caches_restored=False,initially_held=True,
        first_open_tick=release,first_slip_tick=first(pose_lost),
        first_12_wrist_slip_mm=(offset[:12]*1000).round(3),
        first_12_measured_finger_change_rad=delta[:12].round(5),
        first_12_closed_command=cmd_close[:12].tolist(),
        early_restoration_ambiguity=ambiguous,
        valid_for_carry_comparison=not ambiguous,
        criteria='Flag >15 mm wrist-relative slip or >0.20 rad finger change within first 12 steps if still commanding closed. Missing solver or actuator state remains a potential confound.',
        x_cross_tick=x_cross,x_cross_z_mm=None if x_cross is None else float(xyz[x_cross,2]*1e3),
        contact=post['contact'],moving_together=post['sponge']['moving_together'],interior=post['interior'])
def report(folder,spec):
    ROOT=folder.parents[1]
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
    metric=stability(d,reference['part'],spec['probe'])
    return dict(handoff=metric,kind='late',study='single restored state in isolated local physics',assisted=True,
        official=False,autonomous_from_reset=False,controller='single GR00T after restoration',model_module=spec['module'],
        split=spec['split'],episode=spec['episode'],start=spec['start'],variant=spec['variant'],
        probe=spec['probe'],steps=n,rate=50,prefix=4,queries=n//4,first_prior='accepted command preceding snapshot',
        expert_steps_issued=0,post_start_restorations=0,readback=readback,accepted_error=err,
        max_decode_error=decode_err,issued_equals_prefix=True,checkpoint_sha256=spec['sha256'],
        caveats=['no actuator or contact-solver warm start','full local rendering with fresh RGB',
                 'physical displacements and contacts only, no stage credit'],
        physical=physical(d,reference['part']),
        hashes={k:sha(folder/k) for k in ('trace.npz','physical.npz','readback.json','rgb.npz')})


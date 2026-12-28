"""CPU-only readback and pixel validation for an isolated training render."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]/'out/recheck/generalist-render'
def angles(q,qq):
    return (Rotation.from_quat(q).inv()*Rotation.from_quat(qq)).magnitude()
def mae(a,b):
    return np.abs(a.astype(np.int16)-b.astype(np.int16)).mean(axis=(1,2,3))
def stats(x):
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))
def compare(ref,out,cameras):
    nominal=ref['nominal_index']
    ix=np.flatnonzero(ref['kind']=='nominal')
    repeats=np.flatnonzero(ref['kind']=='repeat')
    variants=np.flatnonzero(ref['kind']=='perturbed')
    assert len(variants)==32 and len(ix)==len(repeats)==4 and out['q'].shape==(40,77)
    root=out['root_xyzw']
    desired=ref['requested_root_xyzw']
    assert root.shape==desired.shape==(40,7)
    for x in out.values():assert np.isfinite(x).all()
    obs=dict(position_mm=stats(np.linalg.norm(root[:,:3]-desired[:,:3],axis=1)*1e3),
      angle_deg=stats(np.rad2deg(angles(root[:,3:],desired[:,3:]))),q_abs_max=float(abs(ref['q']-out['q']).max()),
      internal_public_q_max=float(out['q_check'].max()),fixture_state_abs_max=float(out['object_pose_check'].max()))
    pose=(obs['position_mm']['max']<.3 and obs['angle_deg']['max']<.03 and obs['q_abs_max']<1.e-4 and
          obs['internal_public_q_max']<1.e-4 and obs['fixture_state_abs_max']<5.e-4)
    diagnostics={}
    checks=[]
    for name in cameras:
        rgb=out[name]
        orig=ref[name]
        assert rgb.shape==(40,*orig.shape[1:]) and rgb.dtype==np.uint8
        err=mae(rgb[ix],orig)
        repeat=mae(rgb[ix],rgb[repeats])
        varied=mae(rgb[variants],rgb[nominal[variants]])
        d=dict(nominal_per_origin=err,nominal_mae=stats(err),repeat_mae=stats(repeat),
               paired_mae=stats(varied),unique=int(len({v.tobytes() for v in rgb})))
        if name.startswith('first'):
            roi=np.s_[:,250:425,20:465]
            d['nominal_foreground_mae']=stats(mae(rgb[ix][roi],orig[roi]))
            d['repeat_foreground_mae']=stats(mae(rgb[ix][roi],rgb[repeats][roi]))
            d['paired_foreground_mae']=stats(mae(rgb[variants][roi],rgb[nominal[variants]][roi]))
            checks.append(d['nominal_foreground_mae']['median']<24 and
                          d['repeat_foreground_mae']['median']<d['paired_foreground_mae']['median'] and d['paired_foreground_mae']['median']>4)
        diagnostics[name]=d
        checks.append(d['unique']>=36 and d['nominal_mae']['median']<35 and d['repeat_mae']['median']<16)
    dt=out['elapsed_s']
    assert len(dt)==40 and (np.diff(dt)>0).all()
    return dict(pose_pass=bool(pose),rgb_pass=bool(all(checks)),readback=obs,cameras=diagnostics,states=40,
        nominal_states=4,repeat_states=4,paired_variations=32,render_seconds=float(dt[-1]),
        startup_excluded_states_s=float((len(dt)-1)/(dt[-1]-dt[0])),frame_seconds=stats(np.diff(dt)),
        caution='Synthetic training observations only. Joints and base are labels for pose verification. No action labels or successful behavior are implied.')
def analyze(folder):
    source=json.loads((ROOT/'input/source.json').read_text())
    with np.load(ROOT/'input/reference.npz') as r,np.load(folder/'capture.npz') as z:
        out={k:z[k] for k in z.files};ref={k:r[k] for k in r.files}
    report=compare(ref,out,source['cameras'])
    if report['pose_pass'] and report['rgb_pass']:
        # Separate observation-only features from offline labels, diagnostics and sampling metadata.
        with (folder/'observations.npz').open('xb') as f:np.savez(f,q=out['q'],**{k:out[k] for k in source['cameras']})
        with (folder/'labels.npz').open('xb') as f:
            np.savez(f,root_xyzw=out['root_xyzw'],source_observation=ref['source_observation'],
                     kind=ref['kind'],nominal_index=ref['nominal_index'])
    return report
def self_test():
    # Read-only synthetic metadata negatives. RGB witnesses are unmodified original frames.
    with np.load(ROOT/'input/reference.npz') as z:ref={k:z[k] for k in z.files}
    cameras=json.loads((ROOT/'input/source.json').read_text())['cameras']
    z=dict(root_xyzw=ref['requested_root_xyzw'].copy(),q=ref['q'],elapsed_s=np.arange(40)*.05,
           q_check=np.zeros(40),object_pose_check=np.zeros(40))
    for k in cameras:z[k]=ref[k][ref['nominal_index']//10]
    a=compare(ref,z,cameras)
    assert a['pose_pass'] and not a['rgb_pass']
    z['root_xyzw'][5,0]+=.005
    assert not compare(ref,z,cameras)['pose_pass']
    print('Stale RGB and 5 mm pose-error witnesses rejected',flush=True)

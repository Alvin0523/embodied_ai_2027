"""Validate re-render pose against an independent visual landmark on training episode 1.
No model is trained here, and neither the detector nor the landmark is used in serving.
"""
import json,sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'out/recheck/generalist-render'
cv2.setNumThreads(1)
def camera(q):
    default,chain=json.loads((PROJECT/'out/finish/head.json').read_text())
    T=np.eye(4)
    for i,a,axis,b in chain:
        R=np.eye(4)
        R[:3,:3]=Rotation.from_rotvec(np.asarray(axis)*(default[i]+q[i])).as_matrix()
        T=T@a@R@b
    C=np.eye(4)
    C[:3,3]=[.082781626,-.053015078,.031427263]
    C[:3,:3]=Rotation.from_quat([-.094725615,.702703943,.094480690,.698790116]).as_matrix()
    return T@C
def predicted(q,root,xyz):
    R=Rotation.from_quat(root[3:]).as_matrix()
    body=(xyz-root[:3])@R
    cam=camera(q)
    p=(body-cam[:3,3])@cam[:3,:3]
    assert p[2]>.05
    return p[:2]/p[2]*198.967169+[320,240]
def observed(img):
    r,g,b=img.astype(int).transpose(2,0,1)
    region=(g>170)&(g-r>14)&(b-r>9)&(g>=b-4)&(r>125)
    n,_,stats,centers=cv2.connectedComponentsWithStats(region.astype('uint8'))
    candidates=[i for i in range(1,n) if stats[i,-1]>=50]
    if not candidates:return np.array([np.nan,np.nan])
    return centers[max(candidates,key=lambda i:stats[i,-1])]
def info(dist):
    v=dist[np.isfinite(dist)]
    return dict(n=len(v),median=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if len(v) else dict(n=0)
def main(job):
    sys.path.append(str(PROJECT/'ecm2027_sim_track/.venv/lib/python3.12/site-packages'))
    import h5py
    with h5py.File(ROOT/'input/states.hdf5','r') as f:
        xyz=f['data/demo_0/states/rigid_object/spongebody/root_pose'][:,:3]
    with np.load(ROOT/'input/reference.npz') as z:
        idx=np.flatnonzero(z['kind']=='nominal')
        cams=z['first_person_camera_rgb']
        refq=z['q'][idx];refroot=z['requested_root_xyzw'][idx]
        nominal=z['nominal_index']
    expected=np.stack([predicted(q,p,x) for q,p,x in zip(refq,refroot,xyz[idx])])
    found=np.stack([observed(a) for a in cams])
    print('Nominal original projection',expected.round(1),'visual',found.round(1),'error',np.linalg.norm(found-expected,axis=1).round(2))
    if job=='--check':return
    assert job.isdigit()
    d=ROOT/job/'0'
    with np.load(d/'capture.npz') as z:
        pred=np.stack([predicted(q,p,x) for q,p,x in zip(z['q'],z['root_xyzw'],xyz)])
        obs=np.stack([observed(a) for a in z['first_person_camera_rgb']])
    norm=lambda z:np.linalg.norm(z,axis=1)
    dp=pred-pred[nominal]
    do=obs-obs[nominal]
    var=np.arange(len(obs))%10
    active=(var>0)&(var<9)
    summary=dict(nominal_source_errors_px=norm(found-expected),all_rendered_errors_px=info(norm(obs-pred)),
        variant_shift_px=info(norm(do)[active]),matched_shift_errors_px=info(norm(do-dp)[active]),
        stale_previous_errors_px=info(norm(obs-np.roll(pred,1,axis=0))[active]),
        motion_direction_cos=info((np.sum(do*dp,axis=1)/np.maximum(norm(dp)*norm(do),.001))[active]),
        per_origin=[info(norm(obs-pred)[i:i+10]) for i in idx],
        note='Offline independent head camera check on episode 1. Predicted sensor projection of the recorded sponge root from the re-read robot base and measured public q. Observed is the largest cyan connected component in the unaltered observation. Area and centroid biases can be nonzero.')
    print(summary)
    (d/'projection.json').write_text(json.dumps(summary,default=lambda v:np.asarray(v).tolist(),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])

"""Offline training-only camera cross-check for missing rigid-body pose records.

This rough color + backprojection diagnostic is isolated from the policy, labels
and runtime. It cannot observe initial height or the sign of the long axis.
"""
from pathlib import Path
from zipfile import ZipFile
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_codec_approach_audit import INDEX,LOCK,OUT,Overlay,PILOT,RECOVERY,h5py,sha,quant
from tray_geometry import camera,plane

def image(i):
    p=Path(f'out/joint-pilot/frames/{i:03}.npz')
    with ZipFile(p) as z,z.open('first_person_camera_rgb.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert shape[1:]==(480,640,3) and not fortran and dtype==np.dtype('uint8')
        return np.frombuffer(f.read(480*640*3),dtype=dtype).reshape(480,640,3)

def estimate(frame,cam):
    r,g,b=frame[310:461,245:390].astype(int).transpose(2,0,1)
    mask=(g>140)&(g-r>12)&(b-r>4)&(g>=b-9)&(r>98)
    n,l,s,c=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<=1:return None
    j=1+s[1:,-1].argmax()
    y,x=np.where(l==j)
    if not (240<=len(y)<=1000) or min(y.min(),x.min())==0 or x.max()==144 or y.max()==150:return None
    uv=np.stack((x+245,y+310),1)
    # Post-settling plane approximation from the measured rigid subset. No
    # per-episode xyz, tilt or object orientation is used in this function.
    xyz=plane(cam,uv,.76506)
    vals,v=np.linalg.eigh(np.cov(xyz.T))
    if vals[1]<1.3*vals[0]:return None
    axis=float(np.rad2deg(np.arctan2(v[1,1],v[0,1]))%180)
    return np.r_[xyz.mean(0),axis].tolist()
def main():
    if not __debug__:raise RuntimeError('checks required')
    cv2.setNumThreads(1)
    assert sha(INDEX)==LOCK
    rows=json.loads((OUT/'episodes.json').read_text())
    ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
    assert sorted(r['episode']for r in rows)==sorted(ds.rows)
    for j,r in enumerate(rows):
        i=r['episode'];t=r['offset']
        if not t:
            assert 'sponge' in r['poses']
            continue
        assert t in (8,9)
        src,meta,srcinfo=ds.source(i,False)
        assert r['action_hash']==meta['action_hash'] and t==srcinfo['source_offset']
        with h5py.File(src)as f:
            d=f['data/demo_0']
            q=d['obs/joint_pos'][t]
            base=d['states/articulation/robot/root_pose'][t-1]
            assert np.max(abs(base[:3]-r['poses']['base'][1][:3]))<1.e-6
        T=np.eye(4);T[:3,:3]=Rotation.from_quat(base[3:]).as_matrix();T[:3,3]=base[:3]
        r['estimate']=estimate(image(i),T@camera(q))
        if j%150==0:print(j,flush=True)
    q=[r for r in rows if 'estimate' in r]
    a=[r for r in q if r['estimate'] is not None]
    paired=[r for r in a if 'sponge' in r['poses']]
    proxy=[r for r in a if 'sponge' not in r['poses']]
    truth=np.array([r['poses']['sponge'][1]for r in paired])
    approx=np.array([r['estimate']for r in paired])
    other=np.array([r['estimate']for r in proxy])
    error=np.linalg.norm(approx[:,:2]-truth[:,:2],axis=1)
    yaw=abs((approx[:,2]-truth[:,3]+90)%180-90)
    assert len(q)==671 and len([r for r in q if 'sponge' not in r['poses']])==416
    bins=np.arange(0,181,30)
    out=dict(index_sha256=LOCK,split='train',eligible=671,skipped_airborne=131,paired=len(paired),estimated_missing=len(proxy),
             unusable=len(q)-len(a),unknown_n=416,paired_center_error_m=quant(error),paired_axis_error_deg=quant(yaw),
             paired_poses=len(set(tuple(r['poses']['sponge'][0])for r in paired)),paired_z=quant(truth[:,2]),
             approximate_missing_xy_axis=quant(other),missing_axis_histogram30deg=np.histogram(other[:,2],bins)[0].tolist(),
             note='Cross-check only. The first aligned frame after raw 8 or 9 ticks uses observed robot pose and an approximate common settled plane. Absolute center error and modulo-180-degree principal-axis error are empirical on available records, with many repeats. Initial Z and signed orientation remain unavailable. No substitution into labels.')
    p=OUT/'sponge-camera.json'
    value=json.dumps(out,indent=2,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==value
    else:
        stage=p.with_suffix('.tmp');stage.write_text(value);stage.replace(p)
    print(value)
if __name__=='__main__':main()

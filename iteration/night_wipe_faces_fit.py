"""Train-only work envelope and coarse direction sequence after low X+ work.

Commands and integrated odometry are proxies. No demonstration contains a
simulator score or an exact contact label. Use these only for prioritization
and local arm reach, and check actual motion live using the two wrists.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ground_data import load,record,velocity
from transfer_wipe_fit import travel

OUT=Path('out/recheck/night-faces')
NAMES=('x_pos','y_neg','x_neg','y_pos')
DIR=np.array([[1.,0.],[0.,-1.],[-1.,0.],[0.,1.]])


def collect(ep):
    with np.load(f'out/finish/cache/{ep:03}.npz') as data:
        g,u,v=[int(data[k]) for k in ('g','u','v')]
        assert not bool(data['dev']) and record(int(ep))['split']=='train'
    _,a,q=load(int(ep))
    cmd=a[g:v]
    jaw=q[g:v,69]
    tip=cmd[:,7:10]-.21*Rotation.from_quat(cmd[:,10:14]).as_matrix()[:,:,0]
    b=travel(cmd)[:-1]
    r=Rotation.from_euler('z',b[:,2:3]).as_matrix()
    ref=(r@tip[:,:,None])[:,:,0]+np.c_[b[:,:2],np.zeros(len(cmd))]-tip[0]
    xy=np.stack([-ref[:,1],ref[:,0]],axis=1)
    work=((np.arange(len(cmd))>=u-g+130)&(tip[:,2]<1.070)&(tip[:,2]>.76)
          &(jaw>.95)&(jaw<1.665)&(cmd[:,15]<0)&(np.abs(xy).max(axis=1)<.405))
    faces={}
    for name,n in zip(NAMES,DIR):
        d=xy@n
        tangent=np.abs(xy@n[::-1])
        idx=np.flatnonzero(work&(d>.235)&(d<.38)&(tangent<.225))
        if not len(idx):
            continue
        runs=[p for p in np.split(idx,np.where(np.diff(idx)>3)[0]+1) if len(p)>=12]
        if not runs:
            continue
        j=runs[0]
        faces[name]=dict(at=int(j[0]),samples=len(j),depth=float(np.median(d[j])),
                         local=np.median(tip[j],axis=0).tolist(),base=np.median(b[j],axis=0).tolist(),
                         tangent=float(np.median(tangent[j])))
    return dict(episode=int(ep),faces=faces)


def fit():
    with np.load('out/recheck/envelope.npz') as z:
        d=z['arr_4']
        mask=((z['arr_1']==0)&(abs(d[:,0])<.30)&(abs(d[:,1])<.29)
              &(d[:,1]<-.10)&(np.linalg.norm(d[:,:2],axis=1)>.185))
        episodes=z['arr_0'][mask]
    rows=[collect(ep) for ep in episodes]
    summary={}
    for face in NAMES:
        have=[r['faces'] for r in rows if face in r['faces']]
        after=[r for r in have if 'x_pos' in r and r['x_pos']['at']<r[face]['at']]
        def stats(x):
            return np.round(np.percentile(x,[20,50,80],axis=0),4).tolist() if len(x) else None
        summary[face]=dict(count=len(have),after_x_pos=len(after),
            depth=stats([r[face]['depth'] for r in have]),
            local=stats([r[face]['local'] for r in have]),
            tangent=stats([r[face]['tangent'] for r in have]),
            base_shift=stats([np.linalg.norm(np.subtract(r[face]['base'][:2],r['x_pos']['base'][:2])) for r in after]))
    print(json.dumps(summary))
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'job.id').exists()
    (OUT/'fit.json').write_text(json.dumps(dict(episodes=len(rows),summary=summary,percentiles=[20,50,80],
        caveat='Estimated from commanded tip and integrated wheel speeds in the first part grasp frame, with measured loaded jaw. Direction proxies only. No demonstrated face credit is inferred.',
        records=rows),indent=2))


if __name__=='__main__':
    fit()

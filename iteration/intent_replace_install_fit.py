"""Train-only replacement transport summaries, with independent dev pose errors."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from ground_data import load,record
from tray_geometry import transform,arms

O=Path('out/recheck/intent-install')


def sample(r):
    ep=r['ep']
    assert record(ep)['split']==('dev' if r['dev'] else 'train')
    i,j=r['i'],r['j']
    g=r['x'][i-r['v']-1:j-r['v']].numpy()
    peak=int(np.argmax(g[:,3]))
    if peak==0 or peak==len(g)-1:
        return dict(ep=ep,dev=r['dev'],excluded='no lift-and-descent pair')
    _,a,q=load(ep)
    pre,top,last=[transform(q[k],arms[1])[:3,:3] for k in (i,i+peak,j)]
    act=Rot.from_quat(a[i:j+1,10:14])
    spin=(act[3:]*act[:-3].inv()).magnitude()
    return dict(ep=ep,dev=r['dev'],pre=pre,top=top,last=last,
                rise=g[peak,3]-g[0,3],fall=g[peak,3]-g[-1,3],above=g[-1,2],
                release_step=g[-1,4],lift_step=g[:peak,5].max()*.8,
                lower_step=-g[peak:,5].min()*.8,spin=np.quantile(spin,.95)*.8,
                max_speed=g[:,9].max(),local= g[peak,12:14])


def main():
    torch.set_num_threads(1)
    rows=torch.load('out/recheck/frontier-late/geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
    with ThreadPoolExecutor(3) as pool:
        data=list(pool.map(sample,rows))
    excluded=[r['ep'] for r in data if 'excluded' in r]
    train=[r for r in data if not r['dev'] and 'excluded' not in r]
    dev=[r for r in data if r['dev'] and 'excluded' not in r]
    assert len(train)+len(dev)+len(excluded)==730
    d={k:np.stack([r[k] for r in train]) for k in train[0]}
    def med(k):
        return float(np.median(d[k]))
    def q(k,f):
        return float(np.quantile(d[k],f))
    result={k:med(k) for k in ('rise','fall','above','lift_step','lower_step','spin','max_speed')}
    result.update(ntrain=len(train),excluded=excluded,dev_ids=[r['ep'] for r in dev],
        min_rise=q('rise',.05),min_fall=q('fall',.05),min_above=q('above',.05),
        max_above=q('above',.95),max_step=q('release_step',.95))
    # Rotate the wrist around the fingertip during transit. This is a body-frame
    # change in orientation. It is unwound before descending for both arms.
    delta=d['top']@d['pre'].transpose(0,2,1)
    change=Rot.from_matrix(delta).mean()
    result['tilt']=change.as_rotvec().tolist()
    dev_delta=Rot.from_matrix(np.stack([r['top']@r['pre'].T for r in dev]))
    result['median_dev_peak_deg']={k:float(np.median(np.degrees(err.magnitude())))
        for k,err in [('fixed',dev_delta),('expert',change.inv()*dev_delta)]}
    result['median_dev_lift_error_mm']=float(np.median([abs(r['rise']-result['rise']) for r in dev])*1000)
    O.mkdir(parents=True,exist_ok=True)
    (O/'profile.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)


if __name__=='__main__':
    main()

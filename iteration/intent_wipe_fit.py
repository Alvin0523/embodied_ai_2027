"""Train-only expert geometry at sustained sponge closes and the first base move."""
from pathlib import Path
import json
import numpy as np
import torch
import cv2
from sponge_wrist_axis import axis, wrap

D = Path('out/recheck/intent-wipe')


def fit():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    d=torch.load('out/finish/data.pt',map_location='cpu',mmap=True,weights_only=True)
    ep,t,x,y=[d[k].numpy() for k in ('episode','until','x','target')]
    train=~d['dev'].numpy()
    records=[]
    for j in np.flatnonzero(train & (t==0)):
        if j+24>=len(ep) or ep[j+24]!=ep[j] or t[j+24]!=-96:
            continue
        z=x[j:j+25,5]
        if np.max(z)-z[0]<.24 or not np.all(y[j:j+25,0,22]<0):
            continue
        view=axis(d['im'][j,1].numpy())
        if view is None or view[1]<250:
            continue
        speed=np.linalg.norm(y[j:j+25,0,18:20],axis=1)
        onset=np.flatnonzero(speed>.035)
        k=int(onset[0]) if len(onset) else None
        records.append(dict(ep=int(ep[j]),axis=float(view[0]),area=int(view[1]),height=float(z[0]),
                            base_start=None if k is None else 4*k,
                            start_speed=None if k is None else float(speed[k]),
                            lift_at_start=None if k is None else float(z[k]-z[0])))
    assert len(records)>300 and len({r['ep'] for r in records})==len(records)
    a=np.array([r['axis'] for r in records])
    target=np.median(a)
    residual=np.abs(wrap(a-target))
    limits=np.percentile(residual,[50,75,90])
    result=dict(episodes=len(a),angle_rad=float(target),bounds_rad=limits.tolist(),
                angle_deg=float(np.degrees(target)),bounds_deg=np.degrees(limits).tolist(),
                base_starts=sum(r['base_start'] is not None for r in records))
    for key in ['start_speed','height','lift_at_start','base_start','area']:
        result[key]=np.percentile([r[key] for r in records if r[key] is not None],[10,50,90]).tolist()
    print(result)
    D.mkdir(exist_ok=True)
    (D/'experts.json').write_text(json.dumps(records))
    (D/'fit.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    fit()

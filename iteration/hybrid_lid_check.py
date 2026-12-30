"""Reproduce the historical detection check and test completed live prefixes.
No robot execution. Project root .train-env/bin/python -B iteration/hybrid_lid_check.py
"""
import json,hashlib,cv2,numpy as np,torch
from types import SimpleNamespace
from pathlib import Path
from additional_lid import MoreViews
from hybrid_lid import Supplemental,load,MODELS,PANEL
from night_lid_grade import rows,try_one,display
D=Path('out/recheck/claude-evidence')
def read(p):return json.loads(p.read_text())
def historical():
    panel=read(MODELS.parent/'panel.json')
    assert hashlib.sha256((MODELS.parent/'panel.json').read_bytes()).hexdigest()==PANEL
    sources={k:{x['scene']for x in panel if x['split']==k}for k in ('train','cal','val','evening')}
    for k,u in sources.items():
        assert all(not(u&v)for j,v in sources.items()if j!=k)
    out={'train_clips':sum(x['split']=='train'for x in panel)}
    for split in ('cal','val','evening'):
        ref=read(MODELS/('gate-'+split+'.json'))
        got=[try_one(r,28,.985,.54)for r in rows(split)]
        assert display(got)==ref['summary'] and got==ref['entries']
        out[split]=display(got)
    return out
def check(p,models):
    row=read(p/'summary.json')
    assert not row['assisted']
    m=SimpleNamespace(guard=MoreViews(),authorized=False,transfer=None)
    m.guard.min_quiet=10;m.guard.min_mean=.76
    live=Supplemental(m,models)
    video=next((p/'run'/'episodes').rglob('first_person_camera_rgb.mp4'))
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cut=min(row['steps'],(row['permission']+4 if row['permission'] is not None else row['steps']))
    baseline=read(p/'summary.json')['permission']
    activation=None;reason='none'
    try:
        for t in range(cut):
            if not cap.grab():break
            if t%4:continue
            ok,im=cap.retrieve();assert ok
            m.transfer=t if row['transfer'] is not None and t>=row['transfer'] else None
            sim,yes=live.update(im[:,:,::-1].copy())
            if m.transfer is not None and yes:
                activation=t;reason='supplement'if live.events else 'original'
                break
    finally:cap.release()
    a=np.asarray(live.samples)
    if not len(a):raise ValueError('no valid frames')
    y=np.minimum(a[:,0],a[:,1])
    def robust(v):return float(np.lib.stride_tricks.sliding_window_view(v,28).min(1).max())
    target=row['events'].get('1b_lid_stable_open')
    early=activation is not None and (target is None or activation/50<target)
    z=dict(path=str(p),scene=row['scene'],transfer=row['transfer'],stable=target,base=baseline,proposed=activation,reason=reason,early=early,
           window=[robust(v)for v in (y,a[:,2])],peak_max=float(a[:,2].max()),max_quiet=float(a[:,5].max()),events=live.events)
    print(p, target, baseline, activation,reason,early,np.round(z['window'],3),'quiet',z['max_quiet'],flush=True)
    np.save(D/f"lid-{p.parent.name}-{p.name}.npy",a)
    return z
def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    models=load()
    folders=sorted(p.parent for p in Path('out/recheck/hybrid').glob('*/*/*/summary.json'))
    out=[]
    for p in folders:
        out.append(check(p,models))
    data=dict(rows=out,archive=historical())
    (D/'lid-check.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()

"""Historical camera reconstruction with no robot action and no held test data.
Matched to the scene-disjoint original splits including prototype exclusions.
"""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from hybrid_lid2 import Corroboration,Strong
from night_lid_grade import rows,window,try_one
from settled_lid import region,motion
from hybrid_lid import load
from additional_lid import MoreViews
from types import SimpleNamespace

D=Path('out/recheck/claude-evidence')

def archived(row):
    spec,a,y=row
    original=try_one(row,28,.985,.54)
    transfer=spec['transfer']
    item=dict(folder=spec['folder'],scene=spec['scene'],stable=spec['stable'],v1=original['merged'],extra=None)
    if transfer is None or len(a)<28:return item
    # Fast screen only for windows satisfying every non-motion condition.
    ok=(y.min(1)>.998)&(a[:,1]>.56)&(a[:,0]>.35)&(a[:,4]==0)
    permit=np.flatnonzero(window(ok,28).all(1))+27
    permit=permit[permit*4>=transfer]
    if not len(permit):return item
    # Extract true patches. Cached delta is stale when original <0.48.
    folder=Path(spec['folder'])
    cap=cv2.VideoCapture(str(next(folder.rglob('first_person_camera_rgb.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    start=max(0,int(permit[0])-35)
    cap.set(cv2.CAP_PROP_POS_FRAMES,4*start)
    seen=[]
    gate=Corroboration()
    for i in range(start,int(permit[-1])+1):
        ok,im=cap.read()
        assert ok
        for _ in range(3):cap.grab()
        seen.append(region(im))
        e=motion(seen[-21:]) if len(seen)>=21 else 1.
        if a[i,0]>=.48 and a[i,4]==0 and len(seen)>=21:
            assert abs(e-a[i,2])<.003,(folder,i,e,a[i,2])
        if gate.step(y[i],a[i,1],a[i,0],a[i,4]==0,e) and i*4>=transfer:
            item['extra']=i*4
            break
    cap.release()
    return item


def summarize(data):
    early=lambda r,t:t is not None and (r['stable'] is None or t<50*r['stable'])
    return dict(n=len(data),stable=sum(r['stable'] is not None for r in data),
        v1=sum(r['v1'] is not None for r in data),
        independent=sum(r['extra'] is not None for r in data),
        new=[r['folder']for r in data if r['extra'] is not None and r['v1'] is None],
        early=[r['folder']for r in data if early(r,r['extra']) or early(r,r['v1'])])


def live(folder,models):
    s=json.loads((folder/'summary.json').read_text())
    m=SimpleNamespace(guard=MoreViews(),authorized=False,transfer=None)
    m.guard.min_mean=.76
    m.guard.min_quiet=10
    gate=Strong(m,models)
    c=cv2.VideoCapture(str(next(folder.rglob('first_person_camera_rgb.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    t_end=s['steps'] if s['permission'] is None else s['permission']+4
    advance=None
    for t in range(0,t_end,4):
        ok,im=c.read()
        assert ok
        for _ in range(3):c.grab()
        if s['transfer'] is not None and t>=s['transfer']:m.transfer=s['transfer']
        _,ok=gate.update(im[:,:,::-1].copy())
        if ok and m.transfer is not None:
            advance=t
            break
    c.release()
    return dict(folder=str(folder),scene=s['scene'],stable=s['stable'],actual=s['permission'],
              merged=advance,events=gate.events,quiet_history=list(gate.extra.last),
              early=advance is not None and (s['stable'] is None or advance<50*s['stable']))


def selftest():
    for i in range(7):
        gate=Corroboration()
        for j in range(28):
            x=[[.999,.999],.6,.40,True,.02]
            if j==26:
                if i==0:x[0][1]=.993
                if i==1:x[1]=.55
                if i==2:x[2]=.34
                if i==3:x[3]=False
                if i==4:x[4]=.07
                if i==5:x[4]=float('nan')
            assert gate.step(*x)==(j==27 and i==6)


if __name__=='__main__':
    selftest()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    results={}
    for split in ['cal','val','evening']:
        data=[archived(row)for row in rows(split)]
        results[split]=dict(summary=summarize(data),rows=data)
        print(split,results[split]['summary'],flush=True)
    models=load()
    data=[]
    for p in sorted(Path('out/recheck/hybrid').glob('*/*/*/summary.json')):
        s=json.loads(p.read_text())
        if s['permission'] is None and not s['assisted']:
            data.append(live(p.parent,models))
            print(p.parent,data[-1]['merged'],data[-1]['early'],flush=True)
    results['hybrid']=data
    (D/'lid2-check.json').write_text(json.dumps(results,indent=2)+'\n')

"""Offline, compressed camera audit of recovery evidence. Never import into a policy."""
import json
from pathlib import Path
import numpy as np,cv2,torch
from hybrid_lid import load,reduce,crop
from additional_lid import MoreViews
from settled_lid import motion
D=Path('out/recheck/dock/inspection')
def cases():
    seq=[]
    for f in sorted(Path('out/recheck/hybrid').glob('panel-*/*/*/summary.json')):
        s=json.loads(f.read_text())
        cat=0 if s['permission'] is not None and s['first_close'] is None else 1 if s['premature'] or s['stable'] is None else 2
        seq.append((cat,f.parent,s))
    return sorted(seq,key=lambda x:(x[0],x[1]))
@torch.inference_mode()
def inspect(models,p,s):
    src=next(p.rglob('first_person_camera_rgb.mp4'))
    v=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]) if hasattr(cv2,'CAP_PROP_N_THREADS') else cv2.VideoCapture(str(src))
    guard=np.load(p/'trace.npz')['guard']
    end=min(len(guard),int((s['first_close'] or 2700)/4)+8)
    start=max(0,int((s['permission'] or 600)/4)-38)
    if end-start<16:start=max(0,end-32)
    cam=MoreViews()
    rows=[];buf=[]
    if start:v.set(cv2.CAP_PROP_POS_FRAMES,4*start)
    for k in range(start,end):
        if not v.grab():break
        ok,im=v.retrieve()
        if not ok:break
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        score,ok=cam.update(im)
        rows.append([4*k,guard[k,2],*cam.audit[-1][:2],motion(cam.patches) if len(cam.patches)==21 else 1.,cam.repeat])
        buf.append(crop(im))
        if not all(v.grab() for _ in range(3)):break
    v.release()
    assert len(buf)>2
    x=reduce(torch.from_numpy(np.array(buf)))
    x=torch.stack([x,x[(torch.arange(len(x))-12).clamp_min(0)]],1)
    y=torch.stack([net(x).sigmoid() for net in models],1).numpy()
    return np.c_[rows,y]
if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    models=load()
    for cat,p,s in cases():
        dst=D/(p.parent.name+'_'+p.name+'.npz')
        if dst.exists():continue
        a=inspect(models,p,s)
        np.savez_compressed(dst,a=a)
        print(cat,dst.stem,'last',a[-1].round(3).tolist(),flush=True)

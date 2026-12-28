"""A camera-only lid interlock. Calibration uses recorded autonomous runs, never live simulator state."""
import cv2
import numpy as np
from pathlib import Path
from collections import deque
BASE=Path('out/approach-study/confirm')
FILE=BASE/'lid-evidence-v1.npz'

def visual(rgb):
    # Cover lid interior, rim and cavity. Ignore bottom edge and peripheral table.
    im=cv2.resize(rgb,(64,48),interpolation=cv2.INTER_AREA).astype(np.float32)
    thumb=im[:42,13:51].mean(axis=-1).reshape(-1)
    thumb-=np.mean(thumb)
    return thumb/max(np.linalg.norm(thumb),1.)

class Evidence:
    def __init__(self):
        with np.load(FILE) as z:self.prototypes=z['prototypes']
        self.history=deque(maxlen=36)
        self.enabled=False
    def update(self,rgb):
        score=float((self.prototypes@visual(rgb)).max())
        self.history.append(score)
        if score<.48:self.enabled=False
        if len(self.history)==self.history.maxlen and min(self.history)>.69:self.enabled=True
        return score,self.enabled

def load_frames(d):
    dest=d/'head-features-v1.npy'
    if dest.exists():return np.load(dest)
    cap=cv2.VideoCapture(str(next(d.rglob('first_person_camera_rgb.mp4'))))
    frames=[]
    for k in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():break
        if k%4==0:frames.append(visual(cap.retrieve()[1]))
    cap.release()
    assert frames
    np.save(dest,frames)
    return np.stack(frames)

if __name__=='__main__':
    import json
    cv2.setNumThreads(1)
    cal=[]
    for stage in ('lidonly','lidmean','lidhold','inside','handoff','front','verify'):
        for f in sorted((BASE/stage).glob('*/summary.json')):
            row=json.loads(f.read_text())
            t=row['scores'].get('1b_lid_stable_open')
            a=load_frames(f.parent)
            cal.append((stage,row['k'],t,a))
        print('Cached',stage,flush=True)
    # Fix prototypes exclusively from the first three opening batches.
    bank=np.concatenate([m[round(t*12.5)+1::3] for s,k,t,m in cal if s in ('lidonly','lidmean','lidhold') and t])
    np.savez(FILE,prototypes=bank)
    for s,k,t,m in cal:
        y=(m@bank.T).max(axis=1)
        least=np.lib.stride_tricks.sliding_window_view(y,36).min(-1)
        ready=np.flatnonzero(least>.69)
        first=round((ready[0]+35)*.08,2) if len(ready) else None
        print(s,k,t,first,round(float(least.max()),3),round(float(least[:max(1,int((t or 100)*12.5)-35)].max()),3))

"""Measure lid motion from the upper part of the public head camera."""
import cv2
import numpy as np
from collections import deque
from lid_guard import Evidence,BASE

def region(rgb):
    a=cv2.resize(rgb,(80,60),interpolation=cv2.INTER_AREA)
    return a[:24,19:61].mean(2).astype(np.float32)/255.

def extract(s):
    import json
    cv2.setNumThreads(1)
    for f in sorted((BASE/s).glob('*/summary.json')):
        dest=BASE/'motion-cache'/(s+'-'+f.parent.name+'.npy')
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():continue
        c=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
        images=[]
        for t in range(int(c.get(cv2.CAP_PROP_FRAME_COUNT))):
            if not c.grab():break
            if t%4==0:images.append(region(c.retrieve()[1]))
        c.release()
        assert len(images)>=json.loads(f.read_text())['steps']//4-1
        np.save(dest,images)

def motion(a):
    # Require both the recent appearance and the edges of the lid to stay in place.
    x=np.stack([np.abs(a[-1]-a[i]) for i in (0,len(a)//3,len(a)*2//3)])
    return float(np.max(x.mean((1,2))))

if __name__=='__main__':
    import sys
    for stage in sys.argv[1:]:
        extract(stage)
        print(stage,flush=True)

class SettledEvidence(Evidence):
    """Independent interlock on recent change in the lid image. Never uses episode time."""
    def __init__(self, min_quiet=3):
        super().__init__()
        self.min_quiet=min_quiet
        self.min_mean=0.
        self.patches=deque(maxlen=21)
        self.quiet=0
        self.delta=1.
        self.repeat=0
        self.log=[]
        self.motion_cap=.065
        self.final_deltas=deque(maxlen=4)

    def settled_now(self):
        return len(self.final_deltas)==4 and max(self.final_deltas)<self.motion_cap

    def check(self,score,patch):
        if self.patches and np.array_equal(patch,self.patches[-1]):self.repeat+=1
        else:self.repeat=0
        self.patches.append(patch)
        if not np.isfinite(score) or self.repeat>=2 or score<.48:
            self.enabled=False
            self.history.clear()
            self.quiet=0
            self.final_deltas.clear()
        else:
            self.history.append(score)
            self.delta=motion(self.patches) if len(self.patches)==21 else 1.
            self.quiet=self.quiet+1 if self.delta<.08 else 0
            self.final_deltas.append(self.delta)
            if self.settled_now() and len(self.history)==36 and min(self.history)>.69 and self.quiet>=self.min_quiet and self.repeat==0 and sum(self.history)/len(self.history)>self.min_mean:
                self.enabled=True
        self.log.append([self.delta,self.quiet,self.repeat])
        return score,self.enabled

    def update(self,rgb):
        from lid_guard import visual
        return self.check(float((self.prototypes@visual(rgb)).max()),region(rgb))

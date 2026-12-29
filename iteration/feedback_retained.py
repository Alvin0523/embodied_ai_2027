"""Corroborate a partially occluded sponge from two fresh public images.

Extend retention only after a strict loaded pickup. Never acquire a sponge,
recover a confirmed slip, or authorize a new grip through this check.
"""
import numpy as np,json
from pathlib import Path
from frontier_wipe import GripGate,CAMS
from phase_advance import green,aligned
from tray_geometry import camera,transform,arms,pixels

def corroborate(q,rgb):
    w=transform(q,arms[1])
    c=camera(q)
    u,v=pixels(c,w[:3,3]-.283*w[:3,0])
    if not (np.isfinite([u,v]).all() and 34<u<606 and 34<v<446 and rgb.shape==(480,640,3)):return False
    x,y=int(round(u)),int(round(v))
    r,g,b=rgb[y-34:y+35,x-34:x+35].astype('f').transpose(2,0,1)
    yy,xx=np.ogrid[-34:35,-34:35]
    pad=((xx**2+yy**2<34**2)&(g-r>20)&(b-r>15)&(g>65)&(abs(g-b)<69))
    return bool(pad.sum()>=24)

class ObservedGrip(GripGate):
    def __init__(self,close):
        super().__init__(close)
        self.fit=json.loads(Path("out/recheck/field/retained-wrist-v1.json").read_text())
        assert self.fit['split']=='train' and self.fit['calibrated']>=120
        self.head_prior=None
        self.acquired=False
        self.weak=0
    def observe(self,t,obs):
        if t<self.close-4:return
        image=obs[CAMS[2]]
        fresh=self.previous is not None and not np.array_equal(self.previous,image)
        self.previous=image.copy()
        if t<self.close:return
        detection=green(image) if fresh else None
        original=aligned(detection,self.screen)if detection is not None else None
        angle=float(obs['gripper_pos'][1])
        height=float(obs['eef_pos'][1,2])
        head=obs[CAMS[0]]
        new=self.head_prior is not None and not np.array_equal(head,self.head_prior)
        self.head_prior=head.copy()
        if self.retained():self.acquired=True
        accept=False
        if (not original and self.acquired and self.retained() and fresh and new and
            detection is not None and self.weak<12 and 1.03<angle<1.28):
            recent=self.samples[-6:]
            stable=all(r['fresh'] and r['aligned'] and abs(r['angle']-angle)<.018 for r in recent)
            x,y,area=detection
            cx,cy=self.fit['center']
            near=(abs(x-cx)<6 and self.fit['lower']<=y<=cy+10 and self.fit['area']<=area<=self.fit['upper'])
            prior=recent[-1]['detection']
            continuity=prior is not None and np.hypot(x-prior[0],y-prior[1])<6.
            accept=bool(stable and near and continuity and corroborate(obs['joint_pos'],head))
        self.weak=self.weak+1 if accept else 0
        ok=bool(original or accept)
        state=self.hold.update(attempt_id=1,tick=t,close=True,gripper=angle,wrist_z=height,wrist_aligned=ok)
        self.samples.append(dict(tick=t,fresh=fresh,aligned=ok,angle=angle,height=height,state=state,
                    detection=None if detection is None else detection.tolist(),two_views=accept))

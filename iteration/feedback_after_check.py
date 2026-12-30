"""Read-only reproduction of downstream memory from a successful grip's public sensors."""
from hybrid_after import Memory,HEAD
from hybrid_wipe import _measured
from hybrid_seated import Seated
from feedback_seat_cache import video,cv2,read
from pathlib import Path
import json
import numpy as np

def reconstruct(path):
    root=path.parent
    s=read(path)
    if s.get('premature') or s.get('unsupported') or not s.get('verified_sponge'):return
    z=np.load(root/'robot.npz')
    cmd=np.load(root/'trace.npz')['cmd']
    closes=np.flatnonzero((cmd[:,15]<0)&np.r_[True,cmd[:-1,15]>=0])
    release=int(s['release'])
    if 'policy_release_tick' not in s:release+=s.get('dock_ticks',0)
    grip=int(closes[closes<release][-1])
    pad=int(closes[-1])
    assert grip<release<pad and all(k%4==0 for k in (grip,release,pad))
    cam=video(root,grip,'first_person')
    history=Memory()
    cfg=read(root.parent.parent/'plan.json')[int(root.name)]
    ref=None
    try:
        for t in range(grip,pad+1):
            if not cam.grab():raise ValueError('short camera record')
            if t%4:continue
            i=t//4
            ob=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
            ob[HEAD]=cv2.cvtColor(cam.retrieve()[1],cv2.COLOR_BGR2RGB)
            if t==grip:
                ref=_measured(ob)[0][1].copy()
                if cfg.get('ring'):
                    center=Seated(ref,ob).center
                    if center is not None and np.linalg.norm(center[:2]-ref[:2])<.098:ref[:2]=center[:2]
            history.observe(ob,cmd[t:t+4])
    finally:cam.release()
    def numbers(a):return a.round(4).tolist() if a is not None else None
    return dict(path=str(path),scene=s['scene'],score=s['score'],old=numbers(ref),
        packed=numbers(history.packed),pad=numbers(history.pad),lock=numbers(history.lock.goal),
        confidence=history.lock.confidence,work=numbers(getattr(history,'work',None)),
        safe=history.safe(history.pad,ref) if history.pad is not None else False,
        clearance=history.clearance(history.pad,ref) if history.pad is not None else None)

if __name__=='__main__':
    out=[]
    cv2.setNumThreads(1)
    for path in sorted(Path('out/recheck/hybrid').glob('*/*/*/summary.json')):
        if not path.parts[-4].startswith(('dock','rail','field','seat','mix','gain','point','panel','free')):continue
        r=reconstruct(path)
        if r:
            print(path,r['safe'],r['lock'],r['work'],flush=True)
            out.append(r)
    dst=Path('out/recheck/field/after-memory.json')
    dst.write_text(json.dumps(out,indent=2,default=lambda x:x.item()))
    print('Checked',len(out),sum(bool(r['safe']) for r in out))

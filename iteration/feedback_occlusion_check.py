"""Compare current visual support on recorded carry and drop frames."""
from feedback_occlusion import Reproject,CAMS
from feedback_seat_cache import read,video,cv2
from rim_track import Tracker
from pathlib import Path
import numpy as np,json
D=Path('out/recheck/field')
def check(f,z):
    s=read(f)
    if not s.get('carry') or not s.get('verified_lift'):return
    b=f.parent
    cam=Reproject(Tracker(),z)
    a=dict(np.load(b/'robot.npz'))
    lo=s['carry']
    hi=min((s.get('release') or lo+700)+4,len(a['q'])*4)
    c=video(b,lo,'first_person')
    try:
        for tick in range(lo,hi):
            if not c.grab():break
            if tick%4:continue
            j=tick//4
            frame=cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB)
            q=a['q'][j]
            cam.observe(dict(joint_pos=q,eef_pos=a['p'][j],eef_quat=a['r'][j],**{CAMS[0]:frame}))
            cam.update(frame,q)
    finally:c.release()
    ev=cam.audit
    ids=[k for k,j in enumerate(ev)if j['used']]
    last=np.median([j['center']for j in ev if j['used']],axis=0)if ids else None
    print(f.parts[-3:-1],s['scene'],len(ev),len(ids),ids[:1],ids[-1:],last.round(4)if ids else None,
           max([j['corr']for j in ev[-10:]],default=-1),flush=True)
    return dict(scene=s['scene'],first=lo,events=ev)
if __name__=='__main__':
    cv2.setNumThreads(1)
    a=np.load('out/recheck/hybrid-sponge/drop/TRAIN.npz')
    z=float(np.median(a['object'][:,3,2]));assert .75<z<.80
    H=Path('out/recheck/hybrid')
    results={}
    for name in ['field-left','mix-calibrated','gain-lid','gain-both','seat-vote']:
        for f in sorted(H.glob(name+'/*/*/summary.json')):results[str(f)]=check(f,z)
    (D/'reproject.json').write_text(json.dumps(dict(height=z,episodes=results),default=lambda x:x.tolist() if hasattr(x,'tolist')else float(x)))

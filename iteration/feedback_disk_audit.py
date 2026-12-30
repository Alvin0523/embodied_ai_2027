from feedback_seat_cache import video,cv2
from pathlib import Path
from hybrid_seated import Seated,HEAD,_measured
import numpy as np,json
D=Path('out/recheck/field')
def check(f):
    s=json.loads(f.read_text())
    t=s['first_close']
    if t is None or not s['verified_lift']:return
    j=t//4
    z=np.load(f.with_name('robot.npz'))
    c=video(f.parent,t,'first_person')
    im=cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2RGB);c.release()
    obs=dict(joint_pos=z['q'][j],gripper_pos=z['g'][j],eef_pos=z['p'][j],eef_quat=z['r'][j])
    obs[HEAD]=im
    tip,_,_,_=_measured(obs)
    m=Seated(tip[1],obs)
    print(f.parts[-3:-1],s['scene'],tip[1].round(3),m.center.round(3) if m.center is not None else 'unseen',flush=True)
    return dict(scene=s['scene'],tick=t,tip=tip[1].tolist(),registration=m.reference)
if __name__=='__main__':
    cv2.setNumThreads(1)
    out={}
    for p in ('field-left','mix-*','gain-both','panel-release','dock-full'):
        for f in sorted(Path('out/recheck/hybrid').glob(p+'/*/*/summary.json')):
            out[str(f)]=check(f)
    (D/'disk_registration.json').write_text(json.dumps(out,default=lambda x:x.tolist()))

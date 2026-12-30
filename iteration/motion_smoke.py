"""Exercise all four controllers on recorded sensor samples. No scores are used."""
from landing_policy import Spatial,CAMS,torch,cv2,np
from pathlib import Path
from types import SimpleNamespace
from front_data import projection
import sys
path=next(Path('out/approach-study/confirm/guardedC30').glob('0-*/robot.npz'))
with np.load(path) as z:q=z['q'][:6]
images=[]
for cam in ['first_person','left_hand','right_hand']:
    v=cv2.VideoCapture(str(next(path.parent.rglob(cam+'_camera_rgb.mp4'))))
    values=[]
    for i in range(21):
        ok,b=v.read();assert ok
        if i%4==0:values.append(cv2.cvtColor(b,cv2.COLOR_BGR2RGB))
    images.append(values);v.release()
# Substitute zero tokens only in this dimensional smoke test. Real rollouts use GR00T.
tokens={'vl':torch.zeros(1,192,2048),'image':torch.ones(1,192,dtype=torch.bool)}
with torch.inference_mode():
    for k in range(4):
        model=Spatial(k,motion=True)
        host=SimpleNamespace(m=SimpleNamespace(build=lambda *_:tokens),proj=projection(),cmd=[],probs=[],trace=[],transition=[],transfer=None)
        for j in range(len(q)):
            obs=dict(zip(CAMS,[cam[j] for cam in images]));obs['joint_pos']=q[j]
            a=model.step(host,obs)
            assert np.isfinite(a).all() and a.shape==(16,20) and (a[:,15]>0).all() and len(host.cmd)==j+1
        print('motion',k,'ok',flush=True)

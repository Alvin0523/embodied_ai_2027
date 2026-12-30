from sponge_follow import *
from seat_guard import Seated
import json
from finish_policy import Specialist
from geometry import base
cv2.setNumThreads(1)
for k in (0,1,3):
    f=next((F/'assisted').glob('a5-'+str(k)+'-*'))
    r=json.loads((f/'summary.json').read_text());s=r['release_tick']
    models=[]
    for i in range(4):
        m=Specialist(3,'cpu');m.seat=Seated();m.sponge=Sponge(i%2==0,i<2);models.append(m)
    z=np.load(f/'robot.npz');cmd=np.load(f/'trace.npz')['cmd']
    caps=[cv2.VideoCapture(str(next(f.rglob(cam+'_camera_rgb.mp4')))) for cam in ['first_person','right_hand']]
    for c in caps:c.set(1,s)
    for t in range(s,s+144):
        for v in caps:assert v.grab()
        if t%4 or t==s:continue
        obs={key:c.retrieve()[1][:,:,::-1] for key,c in zip((CAMS[0],CAMS[2]),caps)}
        obs['gripper_pos']=z['g'][t//4]
        raw=torch.from_numpy(z['q'][t//4:t//4+1]).float()
        prev=torch.from_numpy(cmd[t-1:t]).float()
        for m in models:
            u=m.post(obs,raw,prev,t,s)
            assert torch.isfinite(u).all() and u.shape==(16,20) and (u[:,15]>0).all()
            if m.allow_tick is not None:assert t/50>r['scores']['3_part_in_box_stable']
    for v in caps:v.release()
    for m in models:
        a=m.sponge.history
        print(k,m.sponge.variant,'permit',m.allow_tick,'feedback',len(a),np.round(a[-1][1:12],3) if a else None,flush=True)
        if k<2:assert a and a[-1][11]>.1
        else:assert not a and m.allow_tick is None
print('PASS')

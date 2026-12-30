"""CPU-only public replay up to live x+ retreat, followed by failure tests."""
import numpy as np
import cv2
from frontier_wipe_faces import Faces,fixture,ROOT,CAMS,verify,NAMES


def check():
    _,_,s,prefix,first = fixture()
    close = s['next_grip']
    folder = ROOT/'93112'/'0'
    with np.load(folder/'robot.npz') as z:
        p,r,q,g = [z[k] for k in ('p','r','q','g')]
    with np.load(folder/'trace.npz') as z:
        actions = z['cmd']
    video = cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
    assert abs(video.get(5)-50)<.01
    video.set(1,close-4)
    policies = [Faces(prefix,first,close,k) for k in (0,1)]
    for t in range(0,len(actions),4):
        j = t//4
        obs = dict(eef_pos=p[j],eef_quat=r[j],joint_pos=q[j],gripper_pos=g[j])
        if t >= close-4:
            ok,image = video.read()
            assert ok
            obs[CAMS[2]] = image[:,:,::-1].copy()
            for _ in range(3):
                video.grab()
        for w in policies:
            out = w.predict(obs)
            if w.continuation_at is None or w.continuation_at>t:
                assert np.allclose(out,actions[t:t+4],rtol=0,atol=2e-6), t
            assert w.phase!='blocked',(t,w.reason)
        if all(len(w.faces)==2 for w in policies) and t >= policies[0].faces[1]['start']+8:
            break
    video.release()
    for i,w in enumerate(policies):
        assert w.armed and w.faces[0]['contact']==2648 and w.faces[0]['end']<t and w.face==NAMES[1]
        assert w.phase == ('advance' if i==0 else 'align')
        print('Live x+ matches recorded trajectory',w.faces,'next',w.phase)
        changed = dict(obs)
        if i:
            changed['eef_pos'] = p[j].copy()
            changed['eef_pos'][1,2] += .06
        for _ in range(5):
            w.predict(changed)
        assert w.reason == ('grip' if i==0 else 'drift')
        verify(np.concatenate(w.cmd),w)
        print('Verified hold on',w.reason)

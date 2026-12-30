"""CPU-only matched public replays and synthetic low-pressure stops."""
from copy import deepcopy
import cv2
import numpy as np

from frontier_wipe import CAMS
from frontier_wipe_wall import pose
from night_wipe_near import plan,Near,fixture,verify,read,OUT,NEAR,LIVE,evaluate


def check():
    assert __debug__ and read(OUT/'plan.json')==plan()
    cv2.setNumThreads(1)
    for spec in plan()[::2]:
        folder,s,prefix,first=fixture(spec)
        close=s['next_grip']
        cut=len(prefix)
        policies=[Near(prefix,first,close,cap) for cap in (.003,.005)]
        with np.load(folder/'robot.npz') as z:
            p,q,rot,g=[z[k] for k in ('p','q','r','g')]
        video=cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
        assert abs(video.get(5)-50.)<.01
        video.set(1,close-4)
        for t in range(0,cut+4,4):
            j=t//4
            obs=dict(joint_pos=q[j],eef_pos=p[j],eef_quat=rot[j],gripper_pos=g[j])
            if t>=close-4:
                ok,bgr=video.read()
                assert ok
                obs[CAMS[2]]=bgr[:,:,::-1].copy()
                for _ in range(3):
                    video.grab()
            for w in policies:
                out=w.predict(obs)
                if t<cut:
                    assert np.array_equal(out,prefix[t:t+4])
                else:
                    assert w.armed and w.halt is None
                    verify(w,np.concatenate(w.cmd))
        video.release()
        for w in policies:
            stale=deepcopy(w)
            for _ in range(4):
                out=stale.predict(obs)
                assert np.array_equal(out,stale.cmd[-2])
            assert stale.reason=='grip'
            verify(stale,np.concatenate(stale.cmd))
            m=deepcopy(w)
            point,local,frame=pose(obs)
            target=m.cmd[-1][-1,7:10].copy()
            sample=dict(m.gate.samples[-1])
            for t in range(cut+4,cut+LIVE,4):
                diff=frame@(target-local)*.48
                diff[1]=max(diff[1],m.origin[1]-.323-point[1])
                point=point+diff
                local=local+frame.T@diff
                m.gate.samples.append(dict(sample,tick=t))
                nxt=m.advance(t,point,local,frame,target,sample)
                assert np.isfinite(nxt).all() and np.max(np.abs(nxt-target))<=m.rate+1e-6
                if m.phase=='dwell':
                    assert abs((frame@(nxt-local))[1]+m.cap)<1e-6
                target=nxt
            assert m.phase=='finished' and m.touch and m.clear and m.exit-m.touch==48,(m.phase,m.reason,m.touch)
            print('Synthetic extension test',spec['scene'],m.cap,m.touch,m.exit,m.clear)
            events=[dict(type='score_point',point=k,sim_time_s=v)
                    for k,v in read(folder/'summary.json')['scores'].items()]
            assert not evaluate(m,s,events,cut+LIVE,spec['scene'])['near_with_retention']
            events.append(dict(type='score_point',point=NEAR,sim_time_s=(m.touch+28)/50))
            assert evaluate(m,s,events,cut+LIVE,spec['scene'])['near_with_retention']
            m.lost=m.touch+40
            assert not evaluate(m,s,events,cut+LIVE,spec['scene'])['near_with_retention']
    print('Both observed starts and four synthetic pressure and retention checks passed')

"""Verify source identity, live observation handoff, synthetic stops and claims."""
from copy import deepcopy
import cv2
import numpy as np

from frontier_wipe import CAMS
from frontier_wipe_wall import pose
from night_wipe import plan, fixture, verify, evaluate, LIVE_STEPS
from night_wipe_policy import Lower


def replay(pair):
    folder,r,s,prefix,first=fixture(pair[0])
    close=s['next_grip']
    cut=len(prefix)
    assert np.array_equal(prefix,fixture(pair[1])[3])
    policies=[Lower(prefix,first,close,x['mode']) for x in pair]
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
        if pair[0]['scene']==5962:
            assert w.attitude[0][1]>.60
        print('Public replay',w.cut,w.mode,w.attitude[0],w.phase)
        # A synthetic translational tracker with deliberately imperfect tilt
        # tests the state transitions only. It provides no physical result.
        for obstacle in (True,False):
            m=deepcopy(w)
            point,local,frame=pose(obs)
            local=local.copy()
            target=m.cmd[-1][-1,7:10].copy()
            sample=dict(m.gate.samples[-1])
            for t in range(cut+4,cut+LIVE_STEPS,4):
                diff=frame@(target-local)*.65
                bottom=m.floor+(.28 if obstacle else .040)
                diff[2]=max(diff[2],bottom-point[2])
                diff[0]=min(diff[0],m.origin[0]+.272-point[0])
                point=point+diff
                local=local+frame.T@diff
                nxt=m.advance(t,point,local,frame,target,sample)
                assert np.isfinite(nxt).all() and np.max(np.abs(nxt-target))<=m.rate+1e-6
                target=nxt
            if obstacle:
                assert m.reason=='premature obstruction',(m.phase,m.reason,m.down)
            else:
                assert m.phase=='finished' and m.touch and m.clear and m.wall_touch,(m.phase,m.reason)
                events=[dict(type='score_point',point=k,sim_time_s=v) for k,v in r['scores'].items()
                        if not k.startswith('4b_')]
                events.append(dict(type='score_point',point='4b_wipe_floor',sim_time_s=(m.touch+28)/50))
                assert evaluate(m,s,events,cut+LIVE_STEPS)['floor_with_retention']
                m.lost=m.touch+12
                result=evaluate(m,s,events,cut+LIVE_STEPS)
                assert not result['floor_with_retention'] and not result['credited']


def check():
    cv2.setNumThreads(1)
    specs=plan()
    for j in range(0,len(specs),2):
        replay(specs[j:j+2])
    print('All matched entry checks passed')


if __name__=='__main__':
    check()

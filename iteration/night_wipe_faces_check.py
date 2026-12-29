"""Public prefix check, synthetic sequencing, pressure release and duplicate veto."""
from copy import deepcopy
import cv2
import numpy as np
import torch
from frontier_wipe import CAMS
from night_wipe_faces import (OUT,Faces,plan,read,fixture,verify,evaluate,LIVE,NORMAL,SPEED)


def simulate(w,obs,s,events,excess):
    m=deepcopy(w)
    p=m.last.copy()
    local=m.frame.T@(obs['eef_pos'][1]-m.root)
    target=m.cmd[-1][0,7:10].copy()
    initial=m.gate.samples[-1]
    for t in range(m.cut+4,m.cut+LIVE,4):
        body=m.frame@np.r_[m.v*.08*.80,0.]
        m.root=m.root+body
        m.left=m.left+body
        delta=body+m.frame@(target-local)*.48
        rel=p[:2]+delta[:2]-m.origin[:2]
        delta[:2]+=np.clip(rel,[-.288,-.321],[.278,.315])-rel
        p=p+delta
        local=local+m.frame.T@(delta-body)
        sample=dict(initial,tick=t)
        if excess and m.phase=='contact':
            sample['angle']+=.007
        m.gate.samples.append(sample)
        nxt=m.advance(t,p,local,target,sample)
        m.log.append(dict(tick=t,point=p.tolist()))
        assert np.isfinite(nxt).all() and np.abs(nxt-target).max()<m.rate+1e-6
        assert np.linalg.norm(m.v)<=SPEED+1e-6
        if m.v.any():
            assert m.phase=='align'
        if m.phase=='contact':
            n=m.normal
            assert abs((m.frame@(nxt-local))[:2]@n-.0032)<1e-5
        if m.halt is not None:
            assert not m.v.any() and np.array_equal(nxt,target)
            if not excess:
                raise AssertionError((t,m.reason,m.faces,p-m.origin,local,m.root,m.base_target))
        target=nxt
    if excess:
        assert m.reason=='pressure limit' and len(m.faces)==1 and m.faces[0]['clear']<m.cut+LIVE
        return
    assert m.phase=='finished' and len(m.faces)==3 and m.finished<m.cut+LIVE-52,(m.phase,m.faces)
    assert not evaluate(m,s,events,m.cut+LIVE)['credited']
    tagged=events+[dict(type='score_point',point='4b_wipe_wall_'+f['face'],sim_time_s=(f['contact']+24)/50)
                   for f in m.faces]
    result=evaluate(m,s,tagged,m.cut+LIVE)
    assert result['all_walls_with_retention'] and len(result['credited'])==3,result
    m.gate.samples[-1]['fresh']=False
    assert not evaluate(m,s,tagged,m.cut+LIVE)['full_withdrawal']
    m.gate.samples[-1]['fresh']=True
    m.lost=m.faces[0]['contact']+8
    failed=evaluate(m,s,tagged,m.cut+LIVE)
    assert not failed['credited'] and not failed['retained_candidate']
    print('Synthetic only',m.order,'end',m.finished,'peak travel',m.max_body,m.faces,flush=True)


def check():
    assert __debug__ and read(OUT/'plan.json')==plan()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder,s,prefix,first=fixture()
    cut=len(prefix)
    close=s['next_grip']
    runs=[Faces(prefix,first,close,spec['order']) for spec in plan()]
    with np.load(folder/'robot.npz') as z:
        p,r,q,g=[z[k] for k in ('p','r','q','g')]
    events=[dict(type='score_point',point=k,sim_time_s=v)
            for k,v in read(folder/'summary.json')['scores'].items()]
    video=cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
    assert abs(video.get(5)-50.)<.01
    video.set(1,close-4)
    for t in range(0,cut+4,4):
        j=t//4
        obs=dict(eef_pos=p[j],eef_quat=r[j],joint_pos=q[j],gripper_pos=g[j])
        if t>=close-4:
            ok,bgr=video.read()
            assert ok
            obs[CAMS[2]]=bgr[:,:,::-1].copy()
            for _ in range(3):
                video.grab()
        for w in runs:
            out=w.predict(obs)
            if t<cut:
                assert np.array_equal(out,prefix[t:t+4])
            else:
                assert w.armed and w.phase=='clear_x' and w.halt is None,(w.reason,w.floor,w.prior_retreat)
                verify(w,np.concatenate(w.cmd))
    video.release()
    for w in runs:
        altered=dict(obs,eef_pos=obs['eef_pos'].copy())
        altered['eef_pos'][0,1]+=.02
        shifted=deepcopy(w)
        shifted.predict(altered)
        assert shifted.reason=='pose disagreement'
        stale=deepcopy(w)
        for _ in range(4):
            out=stale.predict(obs)
            assert np.array_equal(out,stale.cmd[-2])
        assert stale.reason=='grip'
        verify(stale,np.concatenate(stale.cmd))
        simulate(w,obs,s,events,False)
        simulate(w,obs,s,events,True)
    print('Both assisted fixtures and synthetic branches passed')

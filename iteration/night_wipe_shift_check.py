"""Offline measured replay, body transform checks, and pressure counterfactuals."""
from copy import deepcopy
import json
import cv2
import numpy as np
import torch
from geometry import base
from frontier_wipe import CAMS
from frontier_wipe_wall import pose
from night_wipe_shift import (OUT,CAP,SPEED,Shift,read,plan,baseline,fixture,observed,
                             verify,drive,pressure)


def transforms(q,p,r,prefix,close):
    roots,rot,tips=observed(p,r,q)
    i,j=close//4,len(prefix)//4
    pair_error=float(np.linalg.norm(roots[:,0]-roots[:,1],axis=1).max())
    frame_error=float(np.linalg.norm(rot[:,0]-rot[:,1],axis=(1,2)).max())
    assert pair_error<.003 and frame_error<.005
    # The local base displacements inferred from consecutive public arms
    # should point along the actual non-zero wheel commands on this approach.
    delta=np.diff(roots[i:j+1,1],axis=0)
    local=np.einsum('nij,ni->nj',rot[i:j,1],delta)
    v=base(torch.tensor(prefix)).numpy().reshape(-1,4,3).mean(1)[i:j]
    mask=np.linalg.norm(v[:,:2],axis=1)>.025
    assert mask.sum()>20
    sent=v[mask,:2].sum(axis=0)*.08
    reached=local[mask,:2].sum(axis=0)
    cosine=float(sent@reached/(np.linalg.norm(sent)*np.linalg.norm(reached)))
    assert cosine>.95 and np.linalg.norm(reached)>.25
    decoded=base(torch.tensor(np.pad(np.stack([drive(x) for x in v[:,:2]]),((0,0),(16,0))))).numpy()
    assert np.allclose(decoded[:,:2],v[:,:2],atol=1.e-6) and np.abs(decoded[:,2]).max()<1.e-6
    return dict(moving_samples=int(mask.sum()),max_pair_error_mm=pair_error*1000,
                max_rotation_error=frame_error,commanded_m=sent.tolist(),observed_m=reached.tolist(),cosine=cosine)


def synthetic(w,obs):
    # A synthetic velocity follower exercises body stopping and reach. It
    # changes neither the historical measurements nor any physical result.
    m=deepcopy(w)
    assert m.offset_requested>.025 and m.phase=='reposition' and m.speed.any()
    p,local,frame=pose(obs)
    p,local=p.copy(),local.copy()
    target=m.cmd[-1][0,7:10].copy()
    previous=m.prefix[-1,7:10].copy()
    sample=m.gate.samples[-1]
    for t in range(m.cut+4,m.cut+420,4):
        delta=frame@np.r_[m.speed*.08*.80,0.]
        m.root=m.root+delta
        m.tips[0]+=delta
        p=p+delta+frame@(target-previous)
        local=local+target-previous
        previous=target
        target=m.advance(t,p,local,frame,target,sample)
        assert np.linalg.norm(m.speed)<=SPEED+1e-6
        assert np.abs(target-previous).max()<m.rate+1e-6
        assert m.halt is None,(m.reason,m.max_move,t)
        if m.down is not None:
            assert not m.speed.any() and m.max_move<=CAP
            assert np.linalg.norm(m.root-m.reference)<.014 and m.body_end<m.down
            break
    assert m.down is not None
    return dict(predicted_travel_m=m.max_move,stop_tick=m.body_end)


def check():
    assert __debug__ and read(OUT/'plan.json')==plan()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report=[]
    for spec in plan()[::2]:
        j=spec['pair']
        folder,_,s,prefix,first=fixture(baseline()[j])
        live=OUT.parent/'night-wipe/94267'/str(j)
        reference=read(live/'summary.json')
        close=s['next_grip']
        cut=len(prefix)
        with np.load(live/'robot.npz') as z:
            p,q,r,g=[z[k] for k in ('p','q','r','g')]
        cmd=np.load(live/'trace.npz')['cmd']
        assert np.array_equal(cmd[:cut],prefix)
        rows=transforms(q,p,r,prefix,close)
        policies=[Shift(prefix,first,close,k) for k in (False,True)]
        video=cv2.VideoCapture(str(next(live.rglob('right_hand_camera_rgb.mp4'))))
        assert abs(video.get(5)-50.)<.01
        video.set(1,close-4)
        for t in range(0,reference['contact']+24,4):
            i=t//4
            obs=dict(eef_pos=p[i],eef_quat=r[i],joint_pos=q[i],gripper_pos=g[i])
            if t>=close-4:
                ok,bgr=video.read()
                assert ok
                obs[CAMS[2]]=bgr[:,:,::-1].copy()
                for _ in range(3):
                    video.grab()
            for w in policies:
                if t>cut and w.adjust:
                    continue
                out=w.predict(obs)
                if t<cut:
                    assert np.array_equal(out,prefix[t:t+4])
                elif t==cut:
                    assert w.halt is None and w.armed
                    verify(w,np.concatenate(w.cmd))
                    if w.adjust:
                        rows.update(synthetic(w,obs))
                        blocked=deepcopy(w)
                        altered=dict(obs,eef_pos=obs['eef_pos'].copy())
                        altered['eef_pos'][0,0]+=.02
                        assert (blocked.predict(altered)[:,16:]==0).all() and blocked.reason=='pose disagreement'
                        verify(blocked,np.concatenate(blocked.cmd))
                    stale=deepcopy(w)
                    for _ in range(4):
                        out=stale.predict(obs)
                        assert np.array_equal(out[:,:16],stale.cmd[-2][:,:16]) and not out[:,16:].any()
                    assert stale.reason=='grip'
                    verify(stale,np.concatenate(stale.cmd))
                elif t<reference['contact']+20:
                    assert np.allclose(out,cmd[t:t+4],atol=1e-6,rtol=0),(t,w.phase)
                else:
                    assert w.lift==t and w.lift-w.touch==20 and w.press==6
                    assert w.phase=='lift' and w.halt is None
                    assert out[0,9]>cmd[t,9]+.004 and not out[:,16:].any()
                    verify(w,np.concatenate(w.cmd))
                    summary=pressure(w,reference)
                    assert summary['seat']['count']==6 and summary['seat']['aligned_loaded']==6
                    rows.update(origin=j,adjust_request=policies[1].offset_requested,
                             compression_start=w.touch,early_unload=w.lift,observed_pressure=summary['seat'])
        video.release()
        report.append(rows)
        print(rows)
    assert len(report)==3
    if not (OUT/'job.id').exists():
        (OUT/'checks.json').write_text(json.dumps(report,indent=2))
    print('Six matched handoffs, nonzero motion, failure guards and early unload checks passed')

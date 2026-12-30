"""Causal shadow controls on recorded public frames. No live physics or score claims."""
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import cv2
import torch
from hybrid_sponge import install, CAMS, D, R
from hybrid_sponge_probe import frames, CASES, ROOT

def test(name):
    folder=ROOT/name
    m=json.loads((folder/'summary.json').read_text())
    t0=m.get('release') or m.get('release_tick')
    p=SimpleNamespace(finish=SimpleNamespace(allow_tick=None,close_tick=None,post=lambda *a:None))
    f=p.finish
    guide=install(p,'guided')
    ctrl=np.load(folder/'trace.npz')['cmd']
    diverged=None
    rows=[]
    for t,q,pw,r,g,rgb,wrist in frames(folder,t0+4,t0+180):
        obs=dict(joint_pos=q,eef_pos=pw,eef_quat=r,gripper_pos=g)
        obs[CAMS[0]]=rgb;obs[CAMS[2]]=wrist
        raw=torch.from_numpy(q[None])
        prev=torch.from_numpy(ctrl[t-1:t])
        if t<t0+120:f.post(obs,raw,prev,t,t0)
        else:
            # Isolated unit test of motion dimensions. These forced calls are
            # not seat approvals and are never used in the live controller.
            if f.allow_tick is None:f.allow_tick=t
            out=f.sponge.act(f,obs,raw,prev,t,None,None)
            assert (out[:,15]>0).all() and out.shape==(16,20) and torch.isfinite(out).all()
            assert float(torch.abs(out[:,16:]).max())<=.501
            rows.append(out.numpy()[0])
    assert f.sponge.aim is not None and len(rows)>0
    seat=f.seat
    tracker=guide.track
    tick=f.allow_tick
    guide2=install(p,'guided')
    assert f.sponge is guide2 and guide2 is not guide
    assert f.seat is seat and tracker is guide2.track and f.allow_tick==tick
    # Aligned positive and stale-image negative with an exact synthetic pose.
    # Only controller reachability is tested.
    b=tracker.base
    rot=guide.track.pose
    target=guide.track.target
    local=b[:3,:3].T@(target-b[:3,3])
    aim=local-rot@guide.track.offset
    assert np.isfinite(aim).all()
    return dict(name=name,registration=guide.track.events,first=rows[0].tolist(),samples=len(rows))

def main():
    cv2.setNumThreads(1)
    rows=[]
    for name in [CASES[i] for i in [0,2,4,5,7,8]]:
        r=test(name);rows.append(r)
        print(name,r['registration'],r['first'][16:],flush=True)
    (D/'shadow-check.json').write_text(json.dumps(rows,indent=2))
    print('SHADOW PASS. No simulated or autonomous transitions.')

if __name__=='__main__':main()

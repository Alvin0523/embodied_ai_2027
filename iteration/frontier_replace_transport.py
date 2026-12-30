"""CPU dry run for returning to the old grip, using public readings from saved prefixes.

Run with PYTHONPATH=.cache/tree-libs:iteration:. .train-env/bin/python -B iteration/frontier_replace_transport.py
Outputs are geometric checks only. XY travel estimates assume ideal instantaneous
base velocity and a fixed hand in the moving frame. There is no simulator here.
"""
import json
import cv2
import numpy as np

from frontier_replace import CASES, FORM, HEAD, LIFT, Z, Probe, arms, measured, select, transform
from wipe_anchor import Anchor, predict


def ideal_gap(d, model):
    """Estimate XY convergence if the wrist is already high and rigid to the base."""
    gap=d.copy()
    for i in range(500):
        radius=np.linalg.norm(gap)
        if radius<.02:
            return (4*i)/50
        gap-=.08*predict(gap,model)
        if np.linalg.norm(gap)>=radius:
            return None
    return None


def dry_run(k):
    src,_,cmd=select(k)
    with np.load(src/'robot.npz') as rows:
        q,p,r,g=(rows[key] for key in ('q','p','r','g'))
    cut=len(cmd)
    assert len(q)>cut//4 and cut%4==0
    def obs(t):
        j=t//4
        return dict(joint_pos=q[j],eef_pos=p[j],eef_quat=r[j],gripper_pos=g[j])

    # Exactly one signed close in these prefixes, no sponge offset.
    # A system allowing retries must remember the successful grip candidate.
    anchor=Anchor('onpolicy',0)
    crossing=None
    crosscheck=[]
    for t in range(0,cut,4):
        state=obs(t)
        anchor.observe(state,cmd[t:t+4])
        _,base,origin=measured(state)
        other=transform(state['joint_pos'],arms[0])
        crosscheck.append(np.linalg.norm(state['eef_pos'][0]-origin-base@other[:3,3]))
        if anchor.first is not None and crossing is None and cmd[t,15]<0:
            tip,_=Anchor.pose(state)
            delta=tip-anchor.first
            if np.linalg.norm(delta[:2])>=.05 and 1.<state['gripper_pos'][1]<1.665 and delta[2]>.08:
                crossing=tip
    assert anchor.grips==1 and crossing is not None and max(crosscheck)<.001

    # The visual estimate uses only the final five head observations up to cut.
    probe=Probe(cmd)
    cap=cv2.VideoCapture(str(next(src.rglob(HEAD+'.mp4'))))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,cut-16)
        for t in range(cut-16,cut+1,4):
            ok,img=cap.read()
            assert ok
            probe.t=t
            state=obs(t)
            state[HEAD]=img[:,:,::-1].copy()
            probe.observe(state)
            if t<cut:
                for _ in range(3):
                    assert cap.grab()
    finally:
        cap.release()
    assert probe.t0==cut
    _,base,origin=measured(obs(cut))
    d=((anchor.first-probe.goal)@base)[:2]
    checks={}
    for mode in ('demo','aggregate','disagree','onpolicy'):
        for seed in (0,1):
            model=Anchor(mode,seed).z
            checks[f'{mode}-{seed}']=ideal_gap(d,model)
    start=float(Z-.21*FORM[2,0])
    return dict(prefix=str(src), max_other_hand_error_m=max(crosscheck),
                old_grip_tip_z=float(((anchor.first-origin)@base)[2]),
                extraction_crossing_z=float(((crossing-origin)@base)[2]),
                sponge_model_low=float(anchor.low), estimated_probe_lift_tip_z=start+min(.18,LIFT*.3),
                estimated_full_lift_tip_z=start+LIFT, return_xy_m=d.tolist(),
                return_distance_m=float(np.linalg.norm(d)), ideal_xy_seconds_to_2cm=checks)


if __name__=='__main__':
    cv2.setNumThreads(1)
    print(json.dumps([dry_run(k) for k in range(len(CASES))],indent=2,allow_nan=False))

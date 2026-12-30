"""Review weak wrist evidence at the last approach using actual camera recordings."""
import json,sys
from pathlib import Path
import numpy as np
from unittest.mock import patch
from feedback_retained import ObservedGrip,CAMS,corroborate
from feedback_seat_cache import video,cv2
from phase_advance import green

def evaluate(p):
    h=json.loads((p/'handoff.json').read_text())
    gate=h['gate']
    if not gate:return None
    tick=gate[-1]['tick'];first=tick-76
    if tick%4 or first<gate[0]['tick']:return None
    with np.load(p/'robot.npz')as z:
        q=z['q']
    v=video(p,first,'first_person')
    g=ObservedGrip(h['close'])
    for row in gate[:-20]:
        st=g.hold.update(attempt_id=1,tick=row['tick'],close=True,gripper=row['angle'],
                         wrist_z=row['height'],wrist_aligned=row['aligned'])
        assert st==row['state']
        g.samples.append(row)
    g.acquired=g.retained()
    prior=np.full((2,2,3),1,np.uint8)
    g.previous=prior
    output=[]
    for i,s in enumerate(gate[-20:]):
        t=s['tick']
        assert t==first+4*i
        if i:
            for _ in range(3):v.grab()
        ok,bgr=v.read()
        if not ok:break
        rgb=bgr[:,:,::-1]
        idx=t//4
        o={CAMS[0]:rgb,CAMS[2]:np.full_like(prior,2+i), 'joint_pos':q[idx],
           'gripper_pos':np.array([0.,s['angle']]),'eef_pos':np.array([[0.,0.,0.],[0.,0.,s['height']]])}
        if not s['fresh']:o[CAMS[2]]=g.previous.copy()
        # Keep the actual measured history before testing later sensor rows.
        # Supply logged wrist detections so image re-encoding cannot change
        # their centroids. Recompute both head projection and grip state.
        measured=None if s['detection'] is None else np.asarray(s['detection'])
        with patch('feedback_retained.green',return_value=measured):
            g.observe(t,o)
        cur=g.samples[-1]
        if not s['aligned']:
            output.append((t,bool(cur['two_views']),cur['state']))
    v.release()
    return output
if __name__=='__main__':
    cv2.setNumThreads(1)
    root=Path('out/recheck/hybrid')
    for k in ['101588/0','101629/0','101259/0','101262/1','100976/5','100976/7']:
        p=next(root.glob('*/'+k),None)
        if p is not None:print(k,evaluate(p))

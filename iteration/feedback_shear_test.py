"""Validate folded first-wall load checks without changing the second approach."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from unittest.mock import patch
import hashlib,json,sys
import numpy as np
from feedback_press_retry import Again,pad_slide
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def plan():
    baseline={r['scene']:r for r in plan_for('whole-cleaning')}
    rows=plan_for('whole-shear')
    assert len(rows)==len({r['scene'] for r in rows})==len(baseline)==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for r in rows:assert r==dict(baseline[r['scene']],shear_check=True)
    opts=dict(surface_checks=True,wall='verified',shear_check=True)
    Profile(**opts)
    assert not Profile().shear_check
    for ch in [dict(surface_checks=False),dict(wall='repress'),dict(review_slide=True),
               dict(shear_check=1),dict(free_roll=True),dict(finger_clearance=True)]:
        try:Profile(**{**opts,**ch})
        except ValueError:continue
        raise AssertionError(ch)


def integrate(e,enabled=True,held=True):
    # Reconstruct the 23 logged calls up to the first exit sample. Suppress
    # motion after detection to check that an inhibited policy remains still.
    test=Again(pitch_retry=True)
    test.protect_retry=True
    test.shear_check=enabled
    c=e['t']-56
    p=SimpleNamespace(side_load=e['ref'],age=0,wall_touch=None,halt=None,phase='wall')
    owner=SimpleNamespace(sides=None,failed=None,done=False,pressure=p,
                          gate=SimpleNamespace(retained=lambda:held))
    cmd=np.zeros(19)
    ctx=json.loads(Path(e['source']).with_name('handoff.json').read_text())
    samples={x['tick']:x for x in ctx['gate']}
    with np.load(Path(e['source']).with_name('robot.npz'))as z:
        q,r,pt=[z[k] for k in ['q','r','p']]
    def measured(obs):
        tip=np.zeros((2,3))
        if 0<=owner.diag-c<=40:tip[1,:2]=e['b'][(owner.diag-c)//4][1:3]
        return tip,None,None,None
    with patch('feedback_press_retry._measured',measured):
        for t in range(c-32,c+57,4):
            owner.diag=t
            p.age=t-c+4
            if t==c:p.wall_touch=0;p.depart=np.zeros(3);p.phase='dwell'
            if t>=c+48:p.phase='exit';owner.failed=True
            obs=dict(joint_pos=q[t//4],eef_quat=r[t//4],eef_pos=pt[t//4])
            assert test.apply(owner,obs,cmd,cmd,samples[t]) is cmd
    return test


def main(src):
    plan()
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='4554c3d5ffd54d76987558e4e9b4d997ec00e7095a7243e3f707799e846d8d94'
    data=json.loads(src.read_text())
    outcomes=Counter()
    for e in data:
        a,b,t,ref=e['a'],e['b'],e['t'],e['ref']
        used=pad_slide(a,b,t,ref)
        assert used==e['trigger']
        outcomes[used,e['credit']]+=1
        if not used:continue
        assert not pad_slide(a[:-1],b,t,ref)
        assert not pad_slide(a,b,t-4,ref)
        assert not pad_slide(a,b,t,np.nan)
        for i,j,x in ((0,4,0),(22,2,.20),(20,5,np.nan),(1,0,-1)):
            bad=np.array(a)
            bad[i,j]=x
            assert not pad_slide(list(bad),b,t,ref)
        for j in (1,2):
            still=np.array(b)
            still[-1,j]=still[0,j]+.003
            assert not pad_slide(a,still,t,ref)
        flat=np.array(a)
        flat[:,5]=650.
        assert not pad_slide(list(flat),b,t,ref)
        assert integrate(e).confirmed_slide
        assert not integrate(e,enabled=False).confirmed_slide
        assert not integrate(e,held=False).confirmed_slide
    assert outcomes==Counter({(True,False):17,(False,False):5,(False,True):51})
    print('Folded, original contact, missing views, strain, existing motion vetoes',outcomes)


if __name__=='__main__':
    main(Path(sys.argv[1]))

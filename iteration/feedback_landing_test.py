"""Verify failure forecasting and the bounded placement speed change."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from hybrid_install import Landing,early_cross,landing_risk
from feedback_pair_worker import cases
from hybrid_launch import plan_for
from galbot_client.hybrid_backend import Profile



def plan():
    base={r['scene']:r for r in plan_for('whole-verified')}
    runs=plan_for('whole-landing')
    assert len(runs)==len(base)==20
    for i in range(10):assert cases(runs,i)==(2*i,2*i+1)
    for a in runs:assert a==dict(base[a['scene']],landing=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,landing=True,
              release_guard='unwind',insertion='reactive')
    Profile(**opts)
    for update in (dict(release_guard='both'),dict(landing=1)):
        try:Profile(**{**opts,**update})
        except ValueError:continue
        raise AssertionError(update)



def check(db):
    profile=json.loads(Path('out/recheck/intent-install/profile.json').read_text())
    step=profile['lower_step']
    count=Counter()
    for path,v in db.items():
        a=v['rows']
        ctrl=Landing()
        issued=0
        for i,r in enumerate(a):
            if 'fixture_probe'in r or 'relieve'in r:break
            before=-step
            h=a[max(0,i-3):i+1]
            after=ctrl.step(h,-r['goal'][2],r['actual_goal'][:2],before,step)
            assert before<=after<=0
            if before==after:continue
            issued+=1
            assert ctrl.risk>=.44 and .060<-r['goal'][2]<.098
            if issued>1:continue
            assert len(h)==4
            for update in (dict(grip=.7),dict(phase='open'),dict(tick=0),dict(error=.101),
                           dict(xy=.11),dict(lag=float('nan')),dict(lag=.091)):
                changed=h[:-1]+[dict(h[-1],**update)]
                assert Landing().step(changed,-r['goal'][2],r['actual_goal'][:2],before,step)==before
            assert Landing().step(h,-r['goal'][2],[.1,.1],before,step)==before
            assert Landing().step(h,-r['goal'][2],r['actual_goal'][:2],step,step)==step
        assert issued<=4
        if v['eligible']:
            count['verified' if v['seated'] else 'credited' if v['credited'] else 'miss',bool(issued)]+=1
    print('Recorded outcomes by first intervention',dict(count))
    assert count['miss',True]>0 and count['verified',False]>0


if __name__=='__main__':
    plan()
    check(json.loads(Path(sys.argv[1]).read_text()))
    print('Tracking, open hand, release, pressure and duration bounds passed')

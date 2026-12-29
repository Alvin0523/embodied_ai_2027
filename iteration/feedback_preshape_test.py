"""Motion-gated last-wall checks and optional offline replay on development traces."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from feedback_pair_worker import cases
from hybrid_launch import plan_for
from galbot_client.hybrid_backend import Profile
from hybrid_sponge import OpenHand,intercept_window
from types import SimpleNamespace


def plan():
    base={r['scene']:r for r in plan_for('whole-verified')}
    r=plan_for('whole-preshape')
    assert len(base)==len(r)==20
    for j in range(10):assert cases(r,j)==(2*j,2*j+1)
    for trial in r:assert trial==dict(base[trial['scene']],preshape=True)
    opts=dict(approach_planner='pocket',wall='verified',wrist_response=True,surface_checks=True,preshape=True)
    Profile(**opts)
    for other in (dict(approach_planner='place'),dict(preshape=1),dict(approach_planner=None)):
        try:Profile(**{**opts,**other})
        except ValueError:continue
        raise AssertionError(other)



def example(rows,trial=None):
    log=[]
    def record(t,event,**kwargs):
        log.append(dict(tick=t,event=event,**kwargs))
    hand=SimpleNamespace(lo=np.full(3,-1.),hi=np.full(3,1.),record=record)
    ctrl=OpenHand()
    for row in rows:
        t=int(row[0])
        a=np.array(row)
        blob=a[4:7] if a[6]>0 else None
        speed=np.linalg.norm(a[7:9])
        new=ctrl.adjust(hand,t,a[1:4],blob,speed,a[10],np.eye(3),np.zeros(3),
                        speed<.01,t>=0)
        assert np.all(np.isfinite(new)) and abs(new[1])<=.00601 and new[0]==new[2]==0
        if trial:assert not new.any(),trial
    assert len(log)<=1
    if not log:return None
    assert -5.001<=log[0]['requested_mm']<=6.001
    assert log[0]['tick']<0
    for kw in [dict(t=ctrl.start+60),dict(blob=None),dict(stable=False),dict(jaw=1.05),
               dict(speed=.03),dict(error=np.array([0.,np.nan,0.]))]:
        args=dict(t=ctrl.start+8,error=np.array([-.01,.005,.014]),blob=np.array([56.,50.,670.]),
                  speed=0.,jaw=.01,rot=np.eye(3),dest=np.zeros(3),stable=True,eligible=False)
        args.update(kw)
        assert not ctrl.adjust(hand,**args).any()
    return log[0]


def test(q):
    counts=Counter()
    for v in q.values():
        a=np.asarray(v['rows'])
        e=example(a)
        counts['positive' if e and e['requested_mm']>0 else 'negative' if e else 'unchanged']+=1
        for col,val in ((0,0),(7,.12),(4,80.),(6,-1.),(10,1.1)):
            b=a.copy()
            b[:,col]=val
            assert example(b,trial=str(col)) is None
    assert counts['positive']>0 and counts['negative']>0 and counts['unchanged']>0
    print('Recorded open-hand windows and bounded requests',dict(counts))


if __name__=='__main__':
    plan()
    test(json.loads(Path(sys.argv[1]).read_text()))
    print('Open-hand checks and original 20 positions passed')

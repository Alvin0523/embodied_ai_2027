"""Regression checks for the correction after a measured, unloaded retreat."""
import copy
from collections import Counter
from types import SimpleNamespace
import sys

import numpy as np
from feedback_wrist_response import align_unload, shallow_bend, WristCheck
from galbot_client.hybrid_backend import Profile
from feedback_pair_worker import cases
from hybrid_launch import H, read, plan_for

WEAK = dict(span=.0005, bend=.00035, reach=.252, weak_bend=True)


def device(enabled=True):
    w = WristCheck.__new__(WristCheck)
    w.settle_retry = enabled
    w.link_check = w.load_only = w.retry_align = True
    w.normal = np.array([0., 1.])
    w.tangent = np.array([1., 0.])
    w.frame = np.eye(3)
    w.side_load = 1.43
    w.gate = SimpleNamespace(retained=lambda: True, samples=[])
    w.center = w.origin = np.zeros(2)
    w.floor = .8
    w.height = 1.058
    w.body_step = .0001
    w.retry_begin = 0
    w.retry_position = np.array([0., .1734])
    w.retry_previous = np.array([0., .168])
    w.retry_last_tick = 56
    w.rate = .006
    w.phase = 'align'
    w.good = w.still = 0
    w.faces = [dict(prior_press=dict(deflection=WEAK), settling=[
        dict(t=t, dz=.0005, motion=0., normal=.0036, ready=0) for t in (52,56)])]
    return w


def step(w, t, lead):
    w._finger_tick = t
    w.gate.samples = [dict(fresh=True, aligned=True, state='held', tick=i, angle=1.43) for i in range(t-20,t+1,4)]
    target = np.array([0., lead, 0.])
    return w.align(t,np.array([0., .168, 1.058]),np.zeros(3),target)


def test():
    w = device()
    f = w.faces[-1]
    out, prior = step(w,60,.0036), step(device(False),60,.0036)
    assert -.000751 <= out[1] - prior[1] <= -.00070
    np.testing.assert_array_equal(out[[0,2]],prior[[0,2]])
    assert w.good == 0 and w.phase == 'align'
    step(w,64,.003)
    assert w.good == 1 and w.phase == 'align'
    step(w,68,.0028)
    assert w.phase == 'approach' and not w.retry_align and f['approach'] == 68
    # A signal to shorten the lead is never itself evidence of stability.
    w = device()
    for t in range(60,116,4):
        step(w,t,.0037)
        assert not w.good and w.phase == 'align' and w.faces[-1]['lead_reduction'] <= .0025001
    p = device()
    f = p.faces[-1]
    f['settling'].append(dict(t=60, motion=.00001, dz=.0001, normal=.0036))
    assert align_unload(f,60,0.,0.,.0025) == .00075
    for change in [dict(t=61),dict(dz=.004),dict(normal=.006),dict(motion=.0005),dict(normal=np.nan)]:
        bad = copy.deepcopy(f)
        bad['settling'][-1].update(change)
        assert not align_unload(bad,60,0.,0.,.0025)
    for vals in [(48,0.,0.,.0025), (120,0.,0.,.0025), (60,.003,0.,.0025),
                 (60,0.,-.001,.0025), (60,0.,0.,0.)]:
        assert not align_unload(f,*vals)
    assert not align_unload(dict(f, link_support=20),60,0.,0.,.0025)
    x = dict(span=.0036,bend=.0019,reach=.25,weak_bend=False)
    assert p.needs_retest(dict(deflection=x)) and not device(False).needs_retest(dict(deflection=x))
    assert not p.needs_retest(dict(deflection=x,link_support=41))
    assert not p.needs_retest(dict(deflection=dict(x,reach=.27)))
    assert not shallow_bend(None)
    rows = plan_for('whole-align')
    prior = {a['scene']: a for a in plan_for('whole-slide')}
    for a in rows:
        assert a == dict(prior[a['scene']], settle_retry=True)
        Profile(wall=a['wallctl'],settle_retry=True,wrist_response=True,surface_checks=True,review_slide=True)
    assert len(rows) == len(prior) == 20
    for i in range(10):
        assert cases(rows,i) == (2*i,2*i+1)
    for kw in (dict(settle_retry=True),dict(wall='soft_load',settle_retry=True),
               dict(wall='supported',settle_retry=True,wrist_response=True)):
        try:
            Profile(**kw)
        except ValueError:
            continue
        raise AssertionError('Accepted without wrist and linkage checks')
    print('Limits on motion, lead and correction amount, two-sample stability and profile passed')


def shadow(path):
    from pathlib import Path
    rows=read(Path(path))
    extra=[r for r in rows if not r['link'] and not r['old'] and shallow_bend(r['info'])]
    print(len(rows),'observed dwells on',len(set(r['scene']for r in rows)),
          'starts. Additional warnings',Counter(r['awarded']for r in extra))
    # The gap in the instantaneous wall-normal direction equals the negative
    # sum of the measured motion since the beginning of the align interval.
    for root in ('whole-support','whole-verified','whole-motion','whole-soft','wrist-level'):
        d=H/root
        j=(d/'job.id').read_text().strip()
        for a in sorted((d/j).glob('*/summary.json')):
            if not (a.parent/'handoff.json').exists():continue
            h=read(a.parent/'handoff.json')
            face=next((v for v in h.get('sides',[])if v['face']=='y_pos'),{})
            samples=face.get('settling',[])
            if not samples:continue
            gap=0.
            first=None
            for i,obs in enumerate(samples):
                gap-=obs['motion']
                lag=obs['normal']
                lead=.18*gap-(np.clip(lag,-.001,.001) if abs(lag)>.003 else 0.)
                # The archived summary does not contain body_step. This is
                # a candidate upper bound with that guard examined separately.
                change=align_unload(dict(face,settling=samples[:i+1]),obs['t']-face['retry_align'],0.,lead,.0025)
                if change>1.e-8:
                    first=(obs['t'],round(change*1000,2))
                    break
            s=read(a)
            print(j,a.parent.name,s['scene'],s['points']['4b_wipe_wall_y_pos'],'initial candidate',first)


if __name__ == '__main__':
    test()
    if len(sys.argv)>1:
        shadow(sys.argv[1])

"""Optional archived diagnostic plus public observation tests for the slide check."""
from types import SimpleNamespace
from unittest.mock import patch
import json
from pathlib import Path
import sys

import numpy as np
from feedback_press_retry import Again, pitch_start
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from hybrid_launch import plan_for


def simulate(v, on=True, protected=True, stale=None, load=None, exit=False):
    q = np.zeros(77)
    q[[54, 60, 62, 64]] = [v[k][8] for k in ('q54', 'q60', 'q62', 'q64')]
    obs = dict(joint_pos=q, eef_quat=np.array([[0., 0., 0., 1.], [0., 0., 0., 1.]]))
    press = SimpleNamespace(halt=None, wall_touch=0, phase='dwell', side_load=1.48,
                            load=1.48, bottom=-.09, depart=np.array([-.10, 0., 0.]), origin=np.zeros(3))
    state = SimpleNamespace(pressure=press, failed=None, done=False, sides=None,
                            gate=SimpleNamespace(retained=lambda: True), near=None)
    ctrl = Again(pitch_retry=True)
    ctrl.protect_retry = protected
    ctrl.review_slide = on
    row = np.zeros(20)
    row[13:16] = [1., 1., -1.]
    tips = np.array([[.4, 0., 0.], [0., 0., 0.]])
    with patch('feedback_press_retry._measured', return_value=(tips, np.zeros(3), np.zeros(3), np.diag([1., -1., -1.]))), \
         patch('feedback_press_retry.heading', return_value=v['actual'][8]):
        for j in range(8, 19):
            t = v['age'][j]
            press.age = t + 4
            state.diag = t
            tips[1, :2] = [-v['dx'][j], v['dy'][j]]
            sample = dict(tick=t, angle=1.48 + v['jaw'][j], fresh=bool(v['safe'][j]) and j != stale,
                          aligned=True, state='held')
            assert ctrl.apply(state, obs, row, row, sample) is row
        if not exit:
            return ctrl
        press.phase = 'exit'
        state.diag = 80
        tips[1] = [-.030, 0., 0.]
        sample.update(tick=80, angle=1.48 if load is None else load)
        with patch('feedback_press_retry._fresh', return_value=True):
            out = ctrl.apply(state, obs, row, row, sample)
        if ctrl.started is not None:
            assert ctrl.pitch and 0. <= ctrl.spent <= .005
            assert np.linalg.norm(out[7:10] - row[7:10]) < .0011
            np.testing.assert_array_equal(out[14:], row[14:])
        else:
            np.testing.assert_array_equal(row, out)
        return ctrl


def archive(path):
    rows = json.loads(Path(path).read_text())
    eligible, changed = [], []
    for x in rows:
        v = x['a']
        if len(v['age']) < 19 or v['age'][8:19] != list(range(0, 44, 4)):
            continue
        check = simulate(v)
        if not check.confirmed_slide:
            continue
        eligible.append((x['job'], x['i'], x['hit']))
        for i in range(19, len(v['age'])):
            if not (v['age'][i] >= 48 and v['safe'][i] and v['stationary'][i] and abs(v['jaw'][i]) < .003
                    and abs(v['bias'][i]) < .001 and .064 < v['h'][i] < .130 and v['space'][i] > .285
                    and v['rad'][i] < .315 and v['lag'][i] < .020 and v['nextlag'][i] < .046 and v['ang'][i] < .118):
                continue
            q = np.zeros(77)
            q[[54, 60, 62, 64]] = [v[k][i] for k in ('q54','q60','q62','q64')]
            if pitch_start(q, v['dx'][i], v['left'][i], v['actual'][i], v['req'][i]):
                changed.append((x['job'], x['i'], x['hit']))
                break
    print('Archive', len(rows), 'credited', sum(x['hit'] for x in rows),
          'new warnings', eligible, 'passing exit pose', changed)
    if len(rows) == 289:
        assert sorted(changed) == [(102510, 2, False), (102642, 6, False)]


def test():
    v = dict(q54=[-2.75]*19, q60=[2.55]*19, q62=[-.66]*19, q64=[.18]*19,
             actual=[.57]*19, age=list(range(-32,44,4)), dx=[0.]*19, dy=[-.00069*i for i in range(19)],
             jaw=[.002]*19, safe=[True]*19)
    assert simulate(v).confirmed_slide
    assert simulate(v, exit=True).started == 80
    for kw in (dict(on=False), dict(protected=False), dict(stale=17)):
        ctrl = simulate(v, **kw, exit=True)
        assert ctrl.flag and not ctrl.confirmed_slide and ctrl.started is None
    assert simulate(v, load=1.50, exit=True).started is None
    assert not simulate(dict(v, q54=[.19]*19)).confirmed_slide
    assert not simulate(dict(v, q62=[-.53]*19)).confirmed_slide
    assert not simulate(dict(v, dy=[-.00069*max(0,i-14) for i in range(19)])).confirmed_slide
    assert not simulate(dict(v, dy=[-.00069*min(i,16) for i in range(19)])).confirmed_slide
    assert simulate(dict(v, q62=[-.72]*19)).folded
    ref = {r['scene']: r for r in plan_for('whole-intent')}
    rows = plan_for('whole-slide')
    assert len(ref) == len(rows) == 20
    for r in rows:
        assert r == dict(ref[r['scene']], review_slide=True)
        Profile(wall=r['wallctl'], surface_checks=True, review_slide=True)
    for i in range(10):
        assert cases(rows,i) == (2*i,2*i+1)
    for kv in (dict(review_slide=True), dict(review_slide=1), dict(wall='repress', surface_checks=True, review_slide=True)):
        try:
            Profile(**kv)
        except ValueError:
            pass
        else:
            raise AssertionError('Missing protected recovery')
    print('Sliding window, interrupted evidence, withdrawal veto and one fixed 20-start profile passed')


if __name__ == '__main__':
    test()
    if len(sys.argv) > 1:
        archive(sys.argv[1])

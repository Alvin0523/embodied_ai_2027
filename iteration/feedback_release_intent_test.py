"""Causality, negative controls, and an optional shadow audit of the recorded carries."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from feedback_release_intent import confirm, score
from galbot_client.hybrid_backend import Profile
from hybrid_install import Install, ContactProbe, ReleaseCheck
from hybrid_launch import H, read, plan_for
from feedback_pair_worker import cases


def trajectories():
    h, m = [], []
    for i in range(9):
        h.append(dict(phase='lower', tick=4 * i, grip=1.583, lag=.021 - i * .00065,
                      tip=[.002, -.001, .014], xy=.0023, error=.021))
        m.append(dict(phase='lower', tick=4 * i, estimated=[.001, 0., -.091], target=[0., 0., 0.]))
    return h, m


def integration(mode, probing=False, relieving=False, low_peak=False):
    h, m = trajectories()
    assert not confirm(h[:8], m[:8], m[0]['target'], .092)
    a = Install.__new__(Install)
    a.stage = 'lower'
    a.log = h[:8]
    a.t = 32
    a.cut = 0
    a.old = np.zeros(3)
    a.p = read(Path('out/recheck/intent-install/profile.json'))
    a.placement = SimpleNamespace(samples=m, adjusted=True, mount=a.old, goal=lambda *args: a.old)
    a.peak = .18 if low_peak else .45
    a.start = np.zeros(3)
    a.prev = np.asarray(h[-1]['tip'])
    a.release = a.verifier = None
    a.relief = {'ticks': 100}
    a.mount_height = .092
    a.seated = False
    a.support = 0
    a.corroborate = True
    a.contact_probe = ContactProbe()
    a.release_check = ReleaseCheck()
    a.release_check.mode = mode
    if probing:
        a.contact_probe.start = 0
        a.contact_probe.finished = True
    if relieving:
        a.release_check.started = 20
    a.axis = a.above = np.eye(3)
    a.spin = .05
    a.events, a.before = [], []
    a._observe_release = lambda: None
    a.failed = None
    tip = np.asarray(h[-1]['tip'])
    row = np.zeros(20)
    row[7:10] = tip + [.21, 0., -h[-1]['lag']]
    row[13:16] = [1., 1., -1.]
    a.cmd = [row[None, :]]
    obs = dict(gripper_pos=np.array([0., 1.583]), joint_pos=np.zeros(1), eef_pos=np.zeros(1), eef_quat=np.zeros(1))
    with patch('hybrid_install._measured', return_value=([tip + [.4, 0., 0.], tip],
               tip + [.21, 0., 0.], np.zeros(3), np.eye(3))):
        result = a._action(obs)
    assert a.failed is None
    should = mode == 'intent' and not (probing or relieving or low_peak)
    assert (result[15] > 0) == (a.release == 32) == should
    assert bool(a.log[-1].get('intent_release')) == should
    assert not a.seated
    if should:
        np.testing.assert_array_equal(result[:15], row[:15])
        assert a.stage == 'open' and not np.any(result[16:])


def test():
    before = {r['scene']: r for r in plan_for('whole-soft')}
    plan = plan_for('whole-intent')
    assert len(plan) == len(before) == 20
    for i in range(10):
        assert cases(plan, i) == (2 * i, 2 * i + 1)
    for r in plan:
        assert r == dict(before[r['scene']], release_guard='intent')
        Profile(wall=r['wallctl'], insertion=r['insertion'], release_guard=r['release_guard'],
                surface_checks=r['surface_checks'], wrist_response=r['wrist_response'],
                early_descent=r['early_descent'])
    h, m = trajectories()
    assert not confirm(h[:8], m[:8], m[0]['target'], .092)
    assert confirm(h, m, m[0]['target'], .092)
    for j, key, value in [(0, 'tick', 2), (0, 'phase', 'carry'), (0, 'tip', [0, 0, .040]),
                          (0, 'grip', 1.62), (0, 'grip', np.nan), (0, 'lag', .034),
                          (0, 'xy', .014), (0, 'error', .050), (0, 'lag', .028),
                          (1, 'estimated', [.013, 0, -.091]), (1, 'estimated', [0, 0, -.114]),
                          (1, 'target', [.002, 0, 0]), (1, 'phase', 'carry'), (1, 'tick', 28)]:
        bad = copy.deepcopy((h, m))
        bad[j][-1][key] = value
        assert score(*bad, m[0]['target'], .092) is None, (key, value)
    assert score(h, m[:-1], m[0]['target'], .092) is None
    assert score(h[:7], m[:7], m[0]['target'], .092) is None
    for mode in ('intent', 'unwind', 'both', 'probe_clear'):
        integration(mode)
    integration('intent', probing=True)
    integration('intent', relieving=True)
    integration('intent', low_peak=True)
    print('Release window, stale/invalid/unsafe checks, unchanged variants and 20 uniform participant plans passed')


def shadow():
    fit = read(Path('out/recheck/field/hinge-v1.json'))
    profile = read(Path('out/recheck/intent-install/profile.json'))
    n, triggered, completed = 0, [], []
    for root in sorted(H.iterdir()):
        if root.name.startswith('rl-') or not (root / 'job.id').is_file() or not (root / 'plan.json').is_file():
            continue
        job = (root / 'job.id').read_text().strip()
        if not job.isdigit() or not 101104 <= int(job) <= 102778:
            continue
        for i, c in enumerate(read(root / 'plan.json')):
            folder = root / job / str(i)
            if not all((folder / f).is_file() for f in ('summary.json', 'handoff.json')):
                continue
            s = read(folder / 'summary.json')
            if not s.get('development') or s.get('dock_ticks') or any(s.get(k, True) for k in ('assisted', 'unsupported', 'premature')):
                continue
            late = read(folder / 'handoff.json').get('later') or {}
            table = late.get('install_log') or []
            reg = late.get('registration') or {}
            if not table or not reg.get('visible'):
                continue
            measurements = {x['tick']: x for x in (late.get('measured_correction') or []) if x['phase'] == 'lower'}
            if sum(a['phase'] == 'lower' and a['tick'] in measurements for a in table) < 8:
                continue
            assert s['scene'] == c['scene']
            raw = read(next(folder.glob('run/episodes/*/*/episode_000000/score.json')))
            assert s['points'] == raw['points'] and s['score'] == raw['process_score']
            n += 1
            if s['score'] == 13:
                completed.append((job, i))
            h, m = [], []
            peak = -np.inf
            for a in table:
                if late.get('release') and a['tick'] >= late['release']:
                    break
                h.append(a)
                peak = max(peak, a['tip'][2])
                if a['phase'] != 'lower' or a['tick'] not in measurements:
                    continue
                m.append(measurements[a['tick']])
                if peak - a['tip'][2] >= profile['min_fall'] and confirm(h, m, reg['center'], fit['mount_height']):
                    triggered.append((job, i))
                    print('cue', root.name, i, s['scene'], s['score'], a['tick'], 'release', late.get('release'))
                    break
                if 'fixture_probe' in a or 'relieve' in a:
                    break
    print(n, 'instrumented carries,', len(triggered), 'cues,', len(completed), 'completed,',
          len(set(triggered).intersection(completed)), 'previously complete flagged')


if __name__ == '__main__':
    test()
    if '--shadow' in sys.argv:
        shadow()

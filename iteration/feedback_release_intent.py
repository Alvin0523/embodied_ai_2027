"""Cue for the release window during a stable, centred, lightly loaded descent.

The logit is trained from relative fingertip height, grip and spring lag.
It predicts resemblance to a demonstration window, not contact or seating.
"""
import numpy as np


# Refit and checked by feedback_release_intent_fit.py on 685 training episodes.
WEIGHTS = (1.990430167761939, -0.041067927991464026, -1.4106193236621127,
           -1.1900382307944541, -0.41477702952320344, -0.13349160490452397,
           0.29528471361993186, -0.7680274752606823, 0.22663053536594682)


def features(z, g, lag):
    """Vectorized over the leading axes. Each window ends at the observation."""
    end = z[..., -1] - .0163
    return np.stack([np.ones_like(end), np.abs(end) * 30, end * 20,
                     np.ptp(z, axis=-1) * 20, np.abs(z[..., -1] - z[..., -3]) * 70,
                     np.ptp(g, axis=-1) * 35, np.abs(g[..., -1] - 1.591) * 20,
                     np.abs(lag[..., -1]) * 20, lag[..., -1] * 20], axis=-1).clip(-3, 3)


def score(history, measurements, target, mount_height):
    """No extrapolation over missing or stale object estimates."""
    if len(history) < 8 or len(measurements) < 8:
        return None
    h, m = history[-8:], measurements[-8:]
    first = h[-1]['tick'] - 28
    if not all(a['phase'] == b['phase'] == 'lower' and
               a['tick'] == b['tick'] == first + 4 * i for i, (a, b) in enumerate(zip(h, m))):
        return None
    tip = np.asarray([a['tip'] for a in h], dtype=float)
    est = np.asarray([b['estimated'] for b in m], dtype=float)
    center = np.asarray(target, dtype=float)
    if tip.shape != (8, 3) or est.shape != (8, 3) or center.shape != (3,):
        return None
    if not all(np.array_equal(b['target'], center) for b in m):
        return None
    xy, err, grip, lag = np.array([[a['xy'], a['error'], a['grip'], a['lag']] for a in h], dtype=float).T
    if not np.isfinite(np.r_[tip.ravel(), est.ravel(), center, mount_height, xy, err, grip, lag]).all():
        return None
    z = tip[:, 2] - center[2]
    height = est[:, 2] - center[2] + mount_height
    disk = np.linalg.norm(est[:, :2] - center[:2], axis=1)
    # Require a smooth settling load. The ordinary high-pressure path takes
    # priority whenever it has sufficient evidence of support.
    if not (xy.max() < .012 and err.max() < .048 and disk.max() < .012
            and height.min() > -.016 and height.max() < .023
            and z.min() > .003 and z.max() < .027
            and grip.min() > 1.53 and grip.max() < 1.63 and np.ptp(grip) < .006
            and lag.min() > .002 and lag.max() < .031 and lag[-1] < lag[0] - .001
            and np.linalg.norm(np.ptp(tip, axis=0)) < .003
            and np.linalg.norm(np.ptp(est, axis=0)) < .004):
        return None
    return float(1 / (1 + np.exp(-(features(z, grip, lag) @ WEIGHTS))))


def confirm(history, measurements, target, mount_height):
    """The first positive observation never changes the issued command."""
    value = score(history, measurements, target, mount_height)
    if value is None:
        return False
    history[-1]['intent_score'] = value
    return value >= .80 and history[-2].get('intent_score', 0.) >= .80

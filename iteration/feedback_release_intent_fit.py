"""Reproduce the release cue with training episodes only. Does not start a simulator."""
import json
from pathlib import Path

import numpy as np
import torch
from feedback_release_intent import features, WEIGHTS


OFFSETS = (0, -8, -32, -48, -64, -96, -128)


def windows(rows):
    out = []
    for k in OFFSETS:
        dt = np.arange(k - 28, k + 1, 4)
        a = []
        for r in rows:
            ix = r['j'] - r['v'] - 1 + dt
            assert ix[0] >= 0 and ix[-1] < len(r['x'])
            a.append(r['x'].numpy()[ix])
        sig = np.stack(a)
        out.append(features(sig[:, :, 2], sig[:, :, 0], sig[:, :, 7]))
    return np.stack(out)


def train(x):
    # Two times close to release vs. three times earlier in the same carry.
    # The ambiguous offsets -32 and -48 do not provide supervision.
    z = x[[0, 1, 4, 5, 6]].reshape(-1, x.shape[-1])
    y = np.repeat([1., 1., 0., 0., 0.], x.shape[1])
    weights = np.where(y, 1.5, 1.)
    w = np.zeros(z.shape[1])
    for _ in range(16):
        prob = 1. / (1. + np.exp(-(z @ w)))
        g = z.T @ (weights * (prob - y)) + w * 3.
        a = z.T @ (z * (weights * prob * (1 - prob))[:, None]) + 3 * np.eye(len(w))
        w -= np.linalg.solve(a, g)
    return w


def evaluate():
    torch.set_num_threads(1)
    path = Path('out/recheck')
    rows = torch.load(path / 'frontier-late/geometry-windows.pt', weights_only=True,
                      mmap=True, map_location='cpu')
    meta = json.loads((path / 'intent-install/profile.json').read_text())
    learn = [u for u in rows if not u['dev'] and u['ep'] not in meta['excluded']]
    valid = [u for u in rows if u['dev']]
    assert len(learn) == 685 and len(valid) == 44
    assert len({u['ep'] for u in learn + valid}) == 729
    assert sorted(u['ep'] for u in valid) == sorted(meta['dev_ids'])
    samples = windows(learn)
    w = train(samples)
    print('Recovered weights', w.tolist())
    np.testing.assert_allclose(w, WEIGHTS, atol=1e-9, rtol=1e-9)
    for group, matrix in [('train', samples), ('held-out demos', windows(valid))]:
        pred = 1 / (1 + np.exp(-(matrix @ w)))
        print(group, matrix.shape[1], 'raw cues by offset', dict(zip(OFFSETS, (pred >= .80).sum(axis=1).tolist())))
    # Verify the actual support threshold against the same demonstration frames.
    lag = np.array([r['x'][r['j'] - r['v'] - 1, 7].item() for r in learn])
    print('Lag threshold', 2 * meta['lower_step'], 'reached at release',
          int((lag >= 2 * meta['lower_step']).sum()), 'of', len(lag), 'median', float(np.median(lag)))


if __name__ == '__main__':
    evaluate()

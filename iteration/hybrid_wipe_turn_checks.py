"""Offline counter checks for optional turn after a high, low-load obstruction."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import hybrid_wipe_checks as checks
import hybrid_wipe_v2 as policy


def trial(folder, prealign):
    source = checks.Evidence(folder)
    start = json.loads((folder / "summary.json").read_text())["cut"]
    live = source.begin(start)
    live.prealign = prealign
    obs = source.obs(start)
    live.gate.samples = source.wrist[:1 + (start - source.close) // 4]
    sample = live.gate.samples[-1]
    tips, local, root, frame = policy._measured(obs)
    live.armed = True
    live.pressure = policy._Pressure(live.anchor, live.gate, frame, sample, tips[1], local, obs)
    for tick in range(start, len(source.command), 4):
        command = source.sample(live, tick)
        if live.turning or live.failed is not None:
            break
    assert live.turning and live.failed is None, (live.reason, live.events)
    assert not command[:, 16:].any()
    print("Public turn decision", tick, live.turn_reason, live.variation)
    # This ideal kinematic response checks the control math after the branch.
    # It is not a simulation of arm tracking, compliance or grasp stability.
    obs = source.obs(tick)
    obs["eef_quat"] = obs["eef_quat"].copy()
    tips, _, root, frame = policy._measured(obs)
    sample = live.gate.samples[-1]
    first = command[0].copy()
    previous = first.copy()
    initial_axis = Rotation.from_quat(first[10:14]).as_matrix()[:, 0]
    angle = abs(policy._roll(first[10:14], live.target))
    for j in range(120):
        local = previous[7:10].copy()
        rot = Rotation.from_quat(previous[10:14]).as_matrix()
        obs["eef_quat"][1] = Rotation.from_matrix(frame @ rot @ np.diag([1., -1., -1.])).as_quat()
        tips[1] = root + frame @ (local - .21 * rot[:, 0])
        with patch.object(policy, "_measured", return_value=(tips, local, root, frame)):
            current = live._turn(obs, previous, sample)
        new_angle = abs(policy._roll(current[10:14], live.target))
        assert new_angle <= angle + 1.e-6 and angle - new_angle < .02401
        assert np.allclose(Rotation.from_quat(current[10:14]).as_matrix()[:, 0], initial_axis, atol=1.e-5)
        assert np.array_equal(current[:7], first[:7]) and np.array_equal(current[14:], first[14:])
        assert np.abs(current[7:10] - previous[7:10]).max() <= live.pressure.rate + 1.e-6
        assert live.failed is None, live.reason
        angle, previous = new_angle, current
        if not live.turning:
            break
    assert not live.turning and angle < .025 and live.pressure.phase == "lower"
    print("Ideal-response angle control passed", j + 1, "updates", angle, "rad residual")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--weak", type=Path, required=True)
    args = parser.parse_args()
    with patch.object(checks, "LiveWipe", policy.LiveWipe):
        checks.contact(args.retained)
        for prealign in (False, True):
            trial(args.weak, prealign)

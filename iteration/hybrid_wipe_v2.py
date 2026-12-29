"""One guarded reorientation after a weakly supported floor attempt.

The ordinary W12 approach and the pressure policy remain unchanged on clean
contacts. The optional prealign comparison moves the same turn before contact.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hybrid_wipe import LiveWipe as Baseline, _fresh, _measured, _Pressure, make_anchor, remember


def _roll(quaternion, target):
    axes = Rotation.from_quat(quaternion).as_matrix()
    return float(np.arctan2(axes[:, 2] @ target, axes[:, 1] @ target))


class LiveWipe(Baseline):
    def __init__(self, *args, prealign=False, **kwargs):
        super().__init__(*args, **kwargs)
        fit = json.loads(Path("out/recheck/night-roll/fit.json").read_text())
        self.target = np.array(fit["gripper_axis"])
        self.axis = np.array(fit["axis"])
        self.prealign = prealign
        self.turning = self.attempted = False
        self.recent = []
        self.variation = 0.
        self.baseline = None
        self.turn_log = []

    def _eligible(self, prev):
        axes = Rotation.from_quat(prev[10:14]).as_matrix()
        angle = abs(_roll(prev[10:14], self.target))
        return (axes[:, 0] @ self.axis > .985 and abs(axes[2, 1]) > .08
                and .35 < angle <= 1.65)

    def _begin_turn(self, prev, point, sample, reason):
        if self.attempted or not self._eligible(prev):
            return
        self.turning = self.attempted = True
        self.rounds = self.good = self.missing = 0
        self.start_load = sample["angle"]
        self.target_z = self.pressure.floor + .230
        self.center = self.pressure.column.copy()
        self.turn_reason = reason
        self.last = point.copy()
        self._stage("turn_clearance")
        self.events[-1].update(trigger=reason, angle=_roll(prev[10:14], self.target),
                               jaw_change=self.variation)

    def _turn(self, obs, prev, sample):
        pressure = self.pressure
        tips, local, root, frame = _measured(obs)
        point = tips[1]
        clearance = float(point[2] - pressure.floor)
        command = prev.copy()
        command[16:] = 0.
        self.rounds += 1
        fresh = _fresh(sample)
        self.missing = 0 if fresh else self.missing + 1
        if (sample["state"] == "lost" or self.missing >= 4
                or abs(sample["angle"] - self.start_load) > .045):
            self._fail("lost raised grip during turn")
        elif (np.linalg.norm(local - prev[7:10]) > .110 or np.linalg.norm(point - tips[0]) < .245
              or np.linalg.norm(self.center - point[:2]) > .060 or clearance < .092):
            self._fail("insufficient clearance for turn")
        elif self.rounds > 125:
            self._fail("unsettled wrist turn")
        if self.failed is not None or not fresh or not self.gate.retained():
            return command
        self.last = point.copy()
        self.last_root = root.copy()
        xy = self.center - point[:2]
        z = self.target_z - point[2]
        step = frame.T @ np.r_[.18 * xy, .18 * z]
        desired = np.clip(prev[7:10] + step, local - [.068, .068, .030],
                          local + [.068, .068, .030])
        command[7:10] += np.clip(desired - prev[7:10], -pressure.rate, pressure.rate)
        angle = _roll(prev[10:14], self.target)
        measured = Rotation.from_quat(obs["eef_quat"][1]).as_matrix()
        y = -frame.T @ measured[:, 1]
        error = np.arccos(np.clip(y @ self.target, -1., 1.))
        rotation = Rotation.from_quat(prev[10:14])
        lag = np.arccos(np.clip(y @ rotation.as_matrix()[:, 1], -1., 1.))
        if clearance > .185 and np.linalg.norm(xy) < .040 and lag < .34:
            self._stage("turn")
            delta = float(np.clip(angle, -.024, .024))
            command[10:14] = (rotation * Rotation.from_rotvec([delta, 0., 0.])).as_quat()
        self.turn_log.append([self.diag, clearance, float(np.linalg.norm(xy)),
                              float(angle), float(error), float(lag), sample["angle"]])
        settled = abs(angle) < .025 and error < .22 and np.linalg.norm(xy) < .020 and abs(z) < .025
        self.good = self.good + 1 if settled else 0
        if self.good >= 4:
            self.turning = False
            pressure.last = pressure.initial = point.copy()
            pressure.phase = "lower"
            pressure.down = pressure.age
            pressure.touch = pressure.lift = pressure.clear = pressure.wall = pressure.wall_touch = None
            pressure.load = sample["angle"]
            pressure.press = pressure.still = pressure.good = pressure.missing = 0
            self._stage("lower_after_turn")
        return command

    def _command(self, obs, prev, sample):
        if self.failed is not None or self.done:
            return super()._command(obs, prev, sample)
        if self.turning:
            return self._turn(obs, prev, sample)
        if (self.pressure is None and self.align is not None and self.align.allowed is not None
                and _fresh(sample) and self.gate.retained()):
            # Respect the learned entry's own stable alignment as soon as it
            # authorizes descent, before it can descend past the high window.
            tips, local, root, frame = _measured(obs)
            p = tips[1]
            if (np.linalg.norm(p[:2] - self.inset) < .033
                    and .30 < p[2] - root[2] - self.anchor.low < .55):
                self.pressure = _Pressure(self.anchor, self.gate, frame, sample, p, local, obs)
        p = self.pressure
        if p is not None and not self.attempted and self.sides is None and _fresh(sample):
            tips, _, root, frame = _measured(obs)
            point = tips[1]
            if p.phase == "lower" and p.touch is None:
                self.recent = (self.recent + [sample["angle"]])[-8:]
                if self.prealign and point[2] - p.floor > .175 and self.gate.retained():
                    # High arm configurations can be far from the commanded
                    # axis. Wait for the requested and measured tips to agree.
                    axis = Rotation.from_quat(prev[10:14]).as_matrix()[:, 0]
                    projected = root + frame @ (prev[7:10] - .21 * axis)
                    if np.linalg.norm(projected - point) < .035:
                        self._begin_turn(prev, point, sample, "raised prealignment")
            if p.phase in ("seat", "lift", "settle") and p.touch is not None:
                if self.baseline is None:
                    self.baseline = float(np.median(self.recent)) if self.recent else p.load
                if p.phase == "seat":
                    self.variation = max(self.variation, abs(sample["angle"] - self.baseline))
                if (p.phase == "settle" and p.bottom - p.floor > .060
                        and self.variation < .006 and point[2] - p.bottom > .070
                        and self.gate.retained()):
                    self._begin_turn(prev, point, sample, "high obstruction without jaw response")
            if self.turning:
                return self._turn(obs, prev, sample)
        return super()._command(obs, prev, sample)

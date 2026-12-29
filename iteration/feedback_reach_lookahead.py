"""CPU prototype for high, loaded GalBot carries.

Public joint and wrist measurements and the previous accepted wrist command
are separate inputs. All pose targets and calibration come from the caller or
the existing project artifacts. Nothing here modifies a policy or runs actions.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


RIGHT = np.array([51, 54, 56, 58, 60, 62, 64])
LIMITS = np.deg2rad([
    [-172.13, -92.13, -167.13, -107.13, -167.13, -42.13, -88.13],
    [172.13, 92.13, 167.13, 147.13, 167.13, 47.13, 88.13],
])
DT = 4.0 / 50.0
ALPHA = 1.0 - np.exp(-DT * 1400.0 / 320.0)
TIP = .210
HORIZON = 12
INWARD_X = -.020
INWARD_Y = -.255
INWARD_HORIZON = 20
MAX_SERVO_Y = .0095
MAX_ROLL = .14
MAX_TRAVEL = .060


def _array(value, shape):
    x = np.array(value, dtype=np.float64, copy=True)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite {shape} array")
    x.flags.writeable = False
    return x


def _pose_error(goal, current):
    return Rotation.from_matrix(goal @ current.T).as_rotvec()


@dataclass(frozen=True)
class WristCommand:
    """The last accepted right-arm pose expressed in the robot frame."""
    position: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_accepted(cls, row):
        row = np.asarray(row)
        if row.shape not in ((19,), (20,)):
            raise ValueError("Expected one absolute mobile action")
        rot = Rotation.from_quat(_array(row[10:14], (4,))).as_matrix()
        return cls(_array(row[7:10], (3,)), _array(rot, (3, 3)))


@dataclass(frozen=True)
class State:
    """Measured quantities only, in metres and radians."""
    q: np.ndarray
    wrist: np.ndarray
    frame: np.ndarray
    root: np.ndarray
    tip: np.ndarray
    left_tip: np.ndarray
    load: float


@dataclass(frozen=True)
class Target:
    """Values already available to Anchor or Entry in the current episode."""
    phase: str
    world_xy: np.ndarray
    high: float
    workspace_y: float
    gap_decrease: float = 0.


@dataclass(frozen=True)
class Gate:
    fresh: bool
    aligned: bool
    retained: bool
    reference_load: float
    descent_authorized: bool = False


@dataclass(frozen=True)
class EntryProgress:
    """Track accepted roll increments and measured base translation only."""
    active: bool = False
    roll: float = 0.
    translation: float = 0.


@dataclass(frozen=True)
class Proposal:
    """Optional overrides for the next four-tick decision only.

    Apply tip_y upstream of the Anchor position servo. In high Entry only,
    apply roll about the proposed shaft and body_vy to the stationary base.
    Synchronize the next orientation with the accepted command. No field is
    a joint target, a new measurement or a request to descend.
    """
    tip_y: float | None = None
    roll: float = 0.
    body_vy: float = 0.


@dataclass(frozen=True)
class Forecast:
    """Row zero is the measured starting pose. Later rows are estimates.

    Tip positions use the robot frame. Only tip height is in world coordinates.
    Transport distance extrapolates the observed approach speed independently.
    """
    joints: np.ndarray
    tip_local: np.ndarray
    height: np.ndarray
    lag: np.ndarray
    angle: np.ndarray
    tilt: np.ndarray
    distance: np.ndarray


@dataclass(frozen=True)
class Assessment:
    reason: str
    baseline: Forecast | None
    alternative: Forecast | None
    proposal: Proposal | None


class Lookahead:
    def __init__(self, geometry, axis, workspace_xy, rate):
        defaults, arms = geometry
        self.defaults = _array(defaults, (77,))
        self.arms = [
            [(i, _array(pre, (4, 4)), _array(ax, (3,)), _array(post, (4, 4)))
             for i, pre, ax, post in chain] for chain in arms
        ]
        if len(self.arms) != 2 or [j[0] for j in self.arms[1][-7:]] != RIGHT.tolist():
            raise ValueError("Expected GalBot Mobile arm geometry")
        self.lo, self.hi = LIMITS - self.defaults[RIGHT]
        self.axis = _array(axis, (3,))
        self.workspace = _array(workspace_xy, (2,))
        self.rate = float(rate)
        if abs(np.linalg.norm(self.axis) - 1.) > .001 or not .002 < self.rate < .020:
            raise ValueError("Invalid pivot calibration")

    @classmethod
    def from_project(cls, root):
        root = Path(root).expanduser()
        data = root / "out/recheck"
        geometry = json.loads((root / "iteration/kinematics.json").read_text())
        with (np.load(data / "tilt.npz") as tilt,
              np.load(data / "floor.npz") as floor,
              np.load(data / "models/anchor-onpolicy-0.npz") as anchor):
            return cls(geometry, tilt["right"], anchor["low"][:2], floor["rate"])

    def fk(self, q, arm=1):
        """Return the root-relative wrist pose and seven-joint arm Jacobian."""
        pose = np.eye(4)
        origins, axes = [], []
        for i, before, axis, after in self.arms[arm]:
            pose = pose @ before
            axes.append(pose[:3, :3] @ axis)
            origins.append(pose[:3, 3].copy())
            rot = Rotation.from_rotvec(axis * (q[i] + self.defaults[i])).as_matrix()
            pose[:3, :3] = pose[:3, :3] @ rot
            pose = pose @ after
        axes = np.asarray(axes[-7:])
        linear = np.cross(axes, pose[:3, 3] - np.asarray(origins[-7:]))
        return pose, np.concatenate((linear, axes), axis=1).T

    def observe(self, obs):
        q = _array(obs["joint_pos"], (77,))
        pos = _array(obs["eef_pos"], (2, 3))
        quat = _array(obs["eef_quat"], (2, 4))
        tcp = Rotation.from_quat(quat).as_matrix()
        wr = np.stack([self.fk(q, arm)[0] for arm in (0, 1)])
        frame = (tcp * [1., -1., -1.]) @ wr[:, :3, :3].transpose(0, 2, 1)
        base = pos - (frame @ wr[:, :3, 3:4])[:, :, 0]
        if max(np.linalg.norm(base[0]-base[1]), np.linalg.norm(frame[0]-frame[1])) > .008:
            raise ValueError("Inconsistent public wrist frames")
        tips = pos - TIP * tcp[:, :, 0]
        load = _array(obs["gripper_pos"], (2,))[1]
        return State(q, _array(wr[1], (4, 4)), _array(frame[1], (3, 3)),
                     _array(base.mean(0), (3,)), _array(tips[1], (3,)),
                     _array(tips[0], (3,)), float(load))

    def _step(self, q, pose, jac, position, rotation):
        dx = np.r_[position - pose[:3, 3], _pose_error(rotation, pose[:3, :3])]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .01**2 * np.eye(6), dx)
        updated = q.copy()
        updated[RIGHT] = np.clip(q[RIGHT] + np.clip(ALPHA*dq, -1.5*DT, 1.5*DT),
                                 self.lo, self.hi)
        return updated

    @staticmethod
    def _entry_increment(roll, translation):
        return Proposal(roll=max(0., min(.014, MAX_ROLL - roll)),
                        body_vy=max(0., min(.050, (MAX_TRAVEL - translation) / DT)))

    def predict(self, state, accepted, target, *, tip_y=None, assist=None,
                horizon=HORIZON, base_dt=DT, inward=False):
        """Project a geometric servo over a short interval with frozen torso.

        The image-conditioned residual, contact, slipping and future base
        acceleration are omitted. Each real observation replaces the forecast.
        The optional inward path has a fixed, longer assessment period.
        Other extended horizons are for offline stress tests.
        """
        if target.phase not in ("transport", "align"):
            raise ValueError("Use only above-rim transport or alignment")
        if not 1 <= horizon <= 160 or not 0. < base_dt <= DT:
            raise ValueError("Invalid projection length")
        entry = target.phase == "align"
        if (not entry and assist is not None) or (entry and tip_y is not None):
            raise ValueError("The requested intervention belongs to another phase")
        q = state.q.copy()
        p, rot = accepted.position.copy(), accepted.rotation.copy()
        high = float(target.high)
        zone = np.array([self.workspace[0], target.workspace_y if tip_y is None else tip_y])
        if inward:
            if entry or tip_y != INWARD_Y or horizon != INWARD_HORIZON:
                raise ValueError("Inward transport needs the fixed lateral target and horizon")
            zone[0] += INWARD_X
        goal = _array(target.world_xy, (2,))
        if not np.isfinite([high, target.gap_decrease, *zone]).all():
            raise ValueError("Invalid target")
        roll = assist.roll if assist else 0.
        travel = assist.translation if assist else 0.
        root = state.root.copy()
        initial_gap = np.linalg.norm(goal - state.tip[:2])
        decrease = np.clip(target.gap_decrease, 0., .012)
        rows = []
        for k in range(horizon + 1):
            w, jac = self.fk(q)
            hand, measured = w[:3, 3], w[:3, :3]
            local = hand - TIP * measured[:, 0]
            point = root + state.frame @ local
            tilt = np.arccos(np.clip(measured[:, 0] @ self.axis, -1., 1.))
            distance = (np.linalg.norm(goal - point[:2]) if entry
                        else max(0., initial_gap - k * decrease))
            rows.append(np.r_[q[RIGHT], local, point[2], p-hand, np.linalg.norm(_pose_error(rot, measured)),
                              tilt, distance])
            if k == horizon:
                break
            axis = rot[:, 0]
            turn = np.cross(axis, self.axis)
            norm = np.linalg.norm(turn)
            angle = min(.018, np.arctan2(norm, axis @ self.axis)) if distance < .40 else 0.
            new = Rotation.from_rotvec(turn * (angle / max(norm, 1.e-9))).as_matrix() @ rot
            shift = TIP * (new[:, 0] - axis)
            if entry:
                d = state.frame[:2, :2].T @ (goal - point[:2])
                step = np.clip(np.r_[.14*d, .16*(high-.035-point[2])], -.75*self.rate, .75*self.rate)
                desired = p + np.clip(step + shift, -self.rate, self.rate)
                bound = np.array([.070, .070, .035])
                p += np.clip(np.clip(desired, hand-bound, hand+bound)-p, -self.rate, self.rate)
                if assist is not None:
                    change = self._entry_increment(roll, travel)
                    new = new @ Rotation.from_rotvec([change.roll, 0., 0.]).as_matrix()
                    roll += change.roll
                    move = change.body_vy * base_dt
                    travel += move
                    root += state.frame[:, 1] * move
            else:
                if inward and (q[64] <= -1.46 or distance <= .120):
                    zone = self.workspace
                xy = .10 * (zone - (p - TIP * measured[:, 0])[:2])
                dz = .18 * (high - point[2])
                if point[2] > high:
                    xy = np.clip(xy, -self.rate, self.rate)
                    dz = max(dz, min(0., max(-self.rate, hand[2]-p[2]-3*self.rate)))
                if inward:
                    xy[1] = max(-MAX_SERVO_Y, xy[1])
                p += np.r_[np.clip(xy, -.010, .010), dz] + shift
            rot = new
            q = self._step(q, w, jac, p, rot)
        data = np.asarray(rows)
        data.flags.writeable = False
        return Forecast(data[:, :7], data[:, 7:10], data[:, 10], data[:, 11:14],
                        data[:, 14], data[:, 15], data[:, 16])

    def assess(self, state, accepted, target, gate, progress=EntryProgress()):
        """Return a bounded proposal or None. The caller owns all live vetoes."""
        if not (gate.fresh and gate.aligned and gate.retained and not gate.descent_authorized
                and .85 < state.load < 1.665 and abs(state.load - gate.reference_load) < .06
                and state.tip[2] > 1.27 and np.linalg.norm(state.left_tip-state.tip) > .29
                and np.linalg.norm(accepted.position-state.wrist[:3, 3]) < .095
                and np.linalg.norm(_pose_error(accepted.rotation, state.wrist[:3, :3])) < 1.02
                and target.phase in ("transport", "align")):
            return Assessment("live veto", None, None, None)
        if not (0 <= progress.roll <= MAX_ROLL+.0001 and 0 <= progress.translation <= MAX_TRAVEL+.001):
            return Assessment("budget exceeded", None, None, None)
        baseline = self.predict(state, accepted, target)
        if target.phase == "transport":
            return self._transport(state, accepted, target, baseline)
        return self._entry(state, accepted, target, baseline, progress)

    def _transport(self, state, accepted, target, baseline):
        q = state.q
        x = accepted.rotation[:, 0]
        end = baseline.joints[-1]
        if not (.35 < baseline.distance[0] <= .53 and x[0] < -.5 and x[1] < -.24
                and q[62] < -.64 and q[64] < 0. and end[4] < -.025 and end[6] < -.70):
            return Assessment("ordinary transport", baseline, None, None)
        for y in (-.20, -.23, -.255):
            if y >= target.workspace_y - .001:
                continue
            alt = self.predict(state, accepted, target, tip_y=y)
            # Accept the smallest adjustment which restores a positive branch.
            if (alt.joints[-1, 4] >= .015 and alt.joints[:, 6].min() > -1.44
                    and alt.joints[:, 1].max() < self.hi[1]-.015
                    and alt.height.min() > 1.27 and alt.angle.max() < .94
                    and np.linalg.norm(alt.lag, axis=1).max() < .09):
                return Assessment("use lateral reach", baseline, alt, Proposal(tip_y=y))
        return Assessment("unresolved distal risk", baseline, None, None)

    def _entry(self, state, accepted, target, baseline, progress):
        q = state.q
        d = state.frame[:2, :2].T @ (target.world_xy - state.tip[:2])
        onset = (q[54] < -.65 and q[60] > 1.20 and q[62] < -.68 and -.45 < q[64] < .45
                 and d[1] > .065 and baseline.tilt[0] > 1.0 and baseline.joints[-1, 4] > 1.90)
        # A shallower distal angle can still drive the shoulder to its
        # stop. Require agreement from both position and predicted roll.
        narrow = (q[54] < -.90 and 1.05 < q[60] < 1.60 and q[62] < -.68
                  and -.70 < q[64] < -.18 and d[1] > .065
                  and baseline.tilt[0] > 1.0 and baseline.joints[-1, 4] > 1.0)
        # A nearly saturated wrist on the opposite joint branch can leave
        # the high arm unable to align. Require the forecast to confirm that
        # the hand is diverging before engaging either wheel or roll support.
        positive = (getattr(self, 'positive_entry', False) and q[54]<-.59 and q[60]>2.89
                    and q[62]<-.72 and 1.25<q[64]<1.50 and d[1]>.09
                    and baseline.angle[0]>.90 and baseline.joints[-1,6]<1.2)
        if not (onset or narrow or positive or progress.active):
            return Assessment("ordinary alignment", baseline, None, None)
        if not (.032 < baseline.distance[0] < .18 and state.left_tip[2] > 1.15
                and q[60] > .55 and q[54] < .20):
            return Assessment("alignment envelope", baseline, None, None)
        proposal = self._entry_increment(progress.roll, progress.translation)
        if proposal.roll <= 1.e-8 and proposal.body_vy <= 1.e-8:
            return Assessment("alignment budget used", baseline, None, None)
        alt = self.predict(state, accepted, target, assist=progress)
        # Joint 60 is already against its stop on this branch. There must
        # be improvement on both the shoulder and the last wrist joint.
        if positive:
            better = all(alt.joints[-1,i] < baseline.joints[-1,i]-.04 for i in (1,6))
        else:
            better = alt.joints[-1,4] < baseline.joints[-1,4]-.08
        if (alt.height.min() > 1.27 and alt.angle.max() < 1.02
                and np.linalg.norm(alt.lag, axis=1).max() < .095
                and alt.joints[:, 6].min() > -1.48
                and alt.joints[:, 1].max() < self.hi[1]-.010
                and (progress.active or better)):
            return Assessment("share alignment with base", baseline, alt, proposal)
        return Assessment("unresolved alignment risk", baseline, alt, None)

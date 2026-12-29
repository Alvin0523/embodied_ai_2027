"""Public-sensor handoff from a raised retained sponge to a measured replacement grip.

Memory belongs to one environment, from reset through the latest sponge close.
The new controller accepts no simulator, trial identifier, reference trajectory
or score. Its tick counter only records events and identifies fresh gate samples.
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from frontier_replace import HEAD, turn, yawrot
from frontier_replace_fit import tray
from frontier_replace_retry import RAISED
from hybrid_wipe import _measured, _fresh
from tray_geometry import P


def _norm(x):
    return float(np.linalg.norm(x))


def _xy(a, b):
    return _norm(a[:2] - b[:2])


def _wheel(row, velocity):
    x, y = velocity
    row[16:] = [x - y, x + y, x + y, x - y]


def _limit(v, cap):
    return v * min(1., cap / max(1.e-9, _norm(v)))


def _rotation(quat):
    return Rotation.from_quat(quat).as_matrix()


def _right(obs):
    return _rotation(obs["eef_quat"][1]) * [1., -1., -1.]


class _Lock:
    """Five independent public views of the untouched tray, using the trained template."""
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.goal = self.axis = self.view = None
        self.confidence = 0.

    def observe(self, obs, root, frame, reference=None):
        if self.goal is not None:
            return
        rgb = obs[HEAD]
        seen = hashlib.blake2s(np.ascontiguousarray(rgb), digest_size=12).digest()
        detection = tray(rgb, obs["joint_pos"])
        if (detection is None or np.max(np.abs(obs["gripper_pos"])) > .45
                or any(v[0] == seen for v in self.frames)):
            self.frames.clear()
            return
        xy, yaw, score = detection
        # Initial view is from the packing side. A later check may be more
        # frontal, but it must agree with the original tray and table direction.
        left = .12 if reference is None else -.12
        point = root + frame @ np.r_[xy, .79]
        axis = frame @ yawrot(yaw)[:, 0]
        if (not (.18 < xy[0] < .8 and left < xy[1] < .75 and score >= .54)
                or not np.isfinite(np.r_[point, axis, score]).all()
                or (reference is not None and
                    (_norm(point - reference.goal) > .042 or axis @ reference.axis < .985))):
            self.frames.clear()
            return
        self.frames.append((seen, point, axis, xy, score))
        if len(self.frames) < self.frames.maxlen:
            return
        _, points, axes, views, scores = zip(*self.frames)
        center = np.median(points, 0)
        if (np.max(np.linalg.norm(np.stack(points) - center, axis=1)) < .025
                and np.max(np.std(axes, 0)) < .05):
            self.goal = center
            heading = np.median(axes, 0)
            self.axis = heading / _norm(heading)
            self.view = np.median(views, 0)
            self.confidence = float(np.median(scores))


class Memory:
    """Record the release of the loaded old part and the subsequent pad grasp."""
    def __init__(self):
        self.closed = False
        self.packed = self.pad = None
        self.lock = _Lock()

    def observe(self, obs, out):
        # out is the current four-command decision, not a future action label.
        closing = bool(out[0, 15] < 0)
        entering = closing and not self.closed
        opening = self.closed and not closing
        self.closed = bool(out[-1, 15] < 0)
        if opening and 1. < float(obs["gripper_pos"][1]) < 1.665:
            self.packed = _measured(obs)[0][1].copy()
            self.lock = _Lock()
            self.pad = None
        if self.packed is None:
            return
        if entering:
            tips, _, root, frame = _measured(obs)
            self.pad = tips[1].copy()
            self.work = frame.T @ (self.pad - root)
            self.rotation = _right(obs)
            self.wrist_z = float(obs["eef_pos"][1, 2])
        elif not closing and self.lock.goal is None and np.max(np.abs(obs["gripper_pos"])) <= .45:
            _, _, root, frame = _measured(obs)
            self.lock.observe(obs, root, frame)

    def clearance(self, point, interior):
        """Distance to measured release, both template centers and chamber anchor."""
        if self.packed is None or self.lock.goal is None or self.pad is None:
            return None
        goal, axis = self.lock.goal, self.lock.axis
        # Same center-to-center offset as the training matcher. Verify the
        # projected occupied tray against the old measured release separately.
        right = np.r_[axis[1], -axis[0], 0.]
        occupied = goal + (230. / P) * right
        return dict(chamber=_xy(point, interior), replacement=_xy(point, goal),
                    occupied=_xy(point, occupied), packed=_xy(point, self.packed),
                    pack_error=_xy(occupied, self.packed), across=float((point - goal) @ right))

    def safe(self, point, interior):
        gap = self.clearance(point, interior)
        # A template spans 116 × 108 pixels at P pixels/m. Keep a finger and
        # sponge margin beyond each box, also checking the observed old release.
        return bool(gap is not None and gap["pack_error"] < .145 and gap["chamber"] > .42
                    and min(gap[k] for k in ("replacement", "occupied", "packed")) > .245
                    and .245 < gap["across"] < 230. / P - .245)


class LiveAfter:
    """Return a retained pad over its own footprint, then visually acquire the replacement."""
    def __init__(self, memory, anchor, cmd, history, *, gate):
        self.mem, self.gate = memory, gate
        self.cmd, self.history = cmd, history
        self.old = np.asarray(anchor.interior).copy()
        self.p = json.loads(Path("out/recheck/intent-install/profile.json").read_text())
        self.rate = float(anchor.rate)
        # The original training module sets a process-wide CPU thread count
        # on import. Preserve the caller's setting around the legacy import.
        import torch
        threads = torch.get_num_threads()
        try:
            from intent_replace_contact import LearnedContact
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        self.contact = LearnedContact(())
        self.contact.cmd = self.cmd
        self.check = _Lock()
        self.events, self.log = [], []
        self.done = False
        self.failed = self.reason = self.failure = self.pickup = None
        self.close = self.release = self.start = self.peak = None
        self.grasp_view = None
        self.last = self.last_root = self.phase = None
        self.stable = self.missing = self.held = self.waiting = 0
        self.diag = 4 * len(cmd)
        self._stage("return")
        if (not cmd or cmd[-1][-1, 15] >= 0 or gate is None or not gate.retained()
                or not _fresh(gate.samples[-1])):
            self._fail("unverified sponge handoff")
        elif memory.pad is None or not memory.safe(memory.pad, self.old):
            self._fail("missing or unsafe observed pad footprint")
        elif (abs(gate.samples[0]["height"] - memory.wrist_z) > .010
              or not (.22 < memory.work[0] < .68 and -.52 < memory.work[1] < .035)):
            self._fail("sponge pickup geometry disagrees with the retained grasp")
        else:
            self.events[-1]["clearance"] = memory.clearance(memory.pad, self.old)
            self.load = gate.samples[-1]["angle"]
            self.high = max(self.old[2] + .225, memory.pad[2] + self.p["min_rise"])
            # Median Δtip.z at the first release after sponge grasp, 67 TRAIN
            # episodes (sorted finish caches at stride 12, excluding dev).
            self.drop = memory.pad + np.r_[0., 0., .103]

    def clear_margin(self):
        """Use the measured tray axis to center the uncertainty interval.

        The old pad footprint is allowed only if it was already safe. The
        predicted drop stays within 32 mm of it and must satisfy all existing
        clearance checks. The reach controller uses the new offset for both
        the base and arm. Finger timing stays observation-gated.
        """
        if self.failed is not None:return
        c=self.mem.clearance(self.mem.pad,self.old)
        if c is None:return
        width=230./P
        # Leave at least the arm's 22 mm settle window plus 15 mm drift.
        margin=.022+.015
        across=c['across']
        change=float(np.clip(np.clip(across,.245+margin,width-.245-margin)-across,-.032,.032))
        if abs(change)<1.e-5:return
        axis=self.mem.lock.axis
        d=np.r_[axis[1],-axis[0],0.]
        if abs(_norm(d)-1.)>.015:return
        goal=self.drop+change*d
        valid=all(self.mem.safe(goal+v*d,self.old) for v in [-.022,0.,.022])
        if valid:
            self.drop=goal
            self.events[-1].update(adjusted=change,updated_clearance=self.mem.clearance(goal,self.old))

    def _stage(self, phase):
        if phase != self.phase:
            self.phase = phase
            self.events.append(dict(tick=self.diag, phase=phase))
            self.stable = self.waiting = 0

    def _fail(self, message):
        if self.failed is None:
            self.failed = self.diag
            self.reason = self.failure = message
            self._stage("blocked")
            self.events[-1]["reason"] = message

    def _verified(self, obs):
        if self.gate.samples[-1]["tick"] != self.diag:
            self.gate.observe(self.diag, obs)
        sample = self.gate.samples[-1]
        ok = _fresh(sample)
        self.missing = 0 if ok else self.missing + 1
        if (self.missing >= 4 or sample["state"] == "lost"
                or abs(sample["angle"] - self.load) > .085):
            self._fail("lost sponge evidence before release")
        return ok and self.failed is None

    def _drive(self, row, residual):
        v = np.clip(self.contact.drive * residual, -.2, .2)
        _wheel(row, v)

    def _servo(self, row, tip, local, frame, goal, rotation, *, down=False):
        # Feedback at the measured fingertip; compensate for the arm command's
        # changing lever arm when steering back toward the measured pad grasp.
        old = _rotation(row[10:14])
        row[10:14] = turn(row[10:14], rotation, .5 * self.p["spin"])
        new = _rotation(row[10:14])
        delta = .18 * (frame.T @ (goal - tip)) + .21 * (new[:, 0] - old[:, 0])
        cap = self.p["lower_step" if down else "lift_step"]
        margin = np.array([.050, .050, .032])
        desired = np.clip(row[7:10] + delta, local - margin, local + margin)
        step = _limit(desired - row[7:10], cap)
        if down:
            step[2] = max(-self.rate, step[2])
        row[7:10] += step

    def _return(self, row, obs, tip, local, root, frame, speed):
        if not self._verified(obs):
            self.stable = 0
            return
        body = frame.T @ (self.drop - root)
        residual = body[:2] - self.mem.work[:2]
        near = _xy(tip, self.drop)
        lag = _norm(local - row[7:10])
        orientation = frame.T @ self.mem.rotation
        angular = float(Rotation.from_matrix(self.mem.rotation.T @ _right(obs)).magnitude())
        if lag > .105 or not (.155 < local[0] < .805 and -.56 < local[1] < .245):
            self._fail("sponge transport tracking error")
            return
        if self.phase == "return":
            # Do not translate over the lip before the measured high withdrawal.
            high = tip[2] >= self.high - .025
            goal = tip.copy()
            goal[2] = self.high
            rotation = _rotation(row[10:14])
            if high and self.gate.retained():
                if _norm(residual) > .024:
                    self._drive(row, residual)
                    # Use the same observed reach relative to the moving base.
                    goal[:2] = (root + frame @ np.r_[self.mem.work[:2], body[2]])[:2]
                else:
                    goal[:2] = self.drop[:2]
                    rotation = orientation
                settled = (near < .022 and _norm(residual) <= .024 and speed < self.p["max_step"]
                           and angular < .30 and lag < .046 and self.mem.safe(tip, self.old))
                self.stable = self.stable + 1 if settled else 0
                if self.stable >= 3:
                    self._stage("lower")
            else:
                self.stable = 0
            self._servo(row, tip, local, frame, goal, rotation)
            return
        if near > .052 or not self.mem.safe(tip, self.old):
            self._fail("pad moved outside observed clear footprint")
            return
        ready = (near < .019 and abs(tip[2] - self.drop[2]) < self.p["lower_step"]
                 and speed < self.p["max_step"] and lag < .035 and angular < .25)
        self.stable = self.stable + 1 if ready else 0
        if self.stable >= 3:
            row[15] = 1.
            self.release = self.diag
            self._stage("opening")
            self.events[-1].update(tip=tip.tolist(), clearance=self.mem.clearance(tip, self.old))
        else:
            self._servo(row, tip, local, frame, self.drop, orientation, down=True)

    def _empty(self, row, obs, tip, local, root, frame):
        row[15] = 1.
        if self.phase == "opening":
            self.stable = self.stable + 1 if abs(float(obs["gripper_pos"][1])) < .40 else 0
            self.waiting += 1
            if self.stable >= 3:
                self._stage("withdraw")
            elif self.waiting >= 20:
                self._fail("no measured opening after pad release")
            return
        if np.max(np.abs(obs["gripper_pos"])) > .45:
            self._fail("opening not sustained")
            return
        if self.phase == "withdraw":
            clear = self.drop.copy()
            clear[2] += .18
            self._servo(row, tip, local, frame, clear, frame.T @ self.mem.rotation)
            if _norm(row[7:10] - local) > .095:
                self._fail("empty hand tracking error")
            elif tip[2] > clear[2] - .020 and local[2] > RAISED - .045:
                self._stage("relocate")
            return
        # Reacquire from live RGB and reject detections inconsistent with the
        # lock preceding the sponge grasp. When occluded, return toward the
        # earlier viewing geometry with the right hand safely open and high.
        ref = self.mem.lock
        self.check.observe(obs, root, frame, ref)
        if self.check.goal is None:
            delta = (frame.T @ (ref.goal - root))[:2] - ref.view
            if _norm(delta) > .022 and local[2] > RAISED - .05:
                self._drive(row, delta)
                self.waiting = 0
            else:
                self.waiting += 1
                if self.waiting >= 24:
                    self._fail("no fresh corroboration of replacement tray")
            return
        # Retain the original side-view estimate. The occupied-tray template
        # is biased from a frontal view. Its second lock is a veto only.
        probe = self.contact
        probe.goal = ref.goal.copy()
        probe.axis = ref.axis.copy()
        self._stage("acquire")
        self.events[-1].update(head_shift=_norm(ref.goal - self.check.goal),
                               first_confidence=ref.confidence, confidence=self.check.confidence)

    def _acquire(self, obs, tip):
        from intent_replace_contact import ROLES
        probe = self.contact
        # Invoke only the visual/docking feedback method. The original
        # assisted runner and its predict() entry point are never invoked.
        row = probe.live(obs)
        probe.t += 4
        if probe.failed:
            self._fail(probe.failed)
            return row
        if probe.close is not None and self.close is None:
            evidence = probe.log[-3:]
            if (len(evidence) != 3 or [s.get("intent_votes") for s in evidence] != [1, 2, 3]
                    or any(s["velocity"] != [0., 0.] for s in evidence)):
                self._fail("no independent stationary wrist consensus")
                return row
            self.visual = []
            for s in evidence:
                intent = s["intent"]
                prob = np.mean(intent["probabilities"], 0)
                self.visual.append(dict(visual_class=ROLES[int(prob.argmax())],
                                        probabilities=prob.tolist(),
                                        delta_m=np.mean(intent["delta"], 0).tolist()))
            self.close = self.diag
            self.start = tip.copy()
            self.peak = float(tip[2])
            self.orientation = _rotation(row[10:14])
            self._stage("lift")
        if self.close is not None:
            if self.diag == self.close + 28 and self.grasp_view is None:
                self.grasp_view = dict(wrist=np.asarray(obs["eef_pos"][1]).tolist(),
                                       axes=_right(obs).tolist(), angle=float(obs["gripper_pos"][1]))
            self.peak = max(self.peak, float(tip[2]))
            supported = 1. < float(obs["gripper_pos"][1]) < 1.665 and tip[2] - self.start[2] >= .08
            self.held = self.held + 1 if supported else 0
            if self.held >= 6 and probe.raised >= 6:
                self.pickup = dict(old=self.old.copy(), start=self.start.copy(),
                                   orientation=self.orientation.copy(), held=self.held,
                                   close=self.close, visual=self.visual, peak=self.peak,
                                   release=self.release, grasp_view=self.grasp_view)
                self.done = True
                self._stage("retained")
        return row

    def _step(self, obs, prev):
        row = prev.copy()
        row[16:] = 0.
        tips, local, root, frame = _measured(obs)
        tip = tips[1]
        speed = np.inf if self.last is None else _norm(tip - self.last)
        if ((self.last_root is not None and _norm(root - self.last_root) > .070)
                or _norm(tips[0] - tip) < .245 or not np.isfinite(obs["gripper_pos"]).all()):
            self._fail("inconsistent pose, grip or arm separation")
            return row
        self.last, self.last_root = tip.copy(), root.copy()
        self.log.append([self.diag, self.phase, *tip.tolist(), float(obs["gripper_pos"][1])])
        if self.release is None:
            self._return(row, obs, tip, local, root, frame, speed)
        elif self.phase in ("opening", "withdraw", "relocate"):
            self._empty(row, obs, tip, local, root, frame)
        else:
            row = self._acquire(obs, tip)
        return row

    def predict(self, obs):
        self.diag = 4 * len(self.cmd)
        prev = self.cmd[-1][-1]
        if self.failed is None and not self.done:
            try:
                row = self._step(obs, prev)
            except ValueError as exc:
                self._fail(str(exc))
            if self.failed is None:
                closed = self.release is None or self.close is not None
                if (row.shape != (20,) or not np.isfinite(row).all() or row[14] <= 0
                        or bool(row[15] < 0) != closed or _norm(row[7:10] - prev[7:10]) > .055
                        or (self.close is not None and np.any(row[16:]))):
                    self._fail("invalid downstream action")
        else:
            row = prev.copy()
            row[16:] = 0.
        if self.failed is not None:
            row = prev.copy()
            row[16:] = 0.
        chunk = np.repeat(row[None], 4, axis=0).astype(np.float32, copy=False)
        self.cmd.append(chunk.copy())
        self.history.append((float(obs["gripper_pos"][1]), float(obs["eef_pos"][1, 2])))
        return chunk

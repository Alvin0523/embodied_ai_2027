"""Optional lateral reach correction for a raised, retained GalBot carry.

Install after the alignment hook. Adjust the robot-frame workspace
of Anchor.correct only. The native policy owns the action,
including orientation, wheels, grip, all rate limits and stage transitions.
"""
from dataclasses import dataclass

import numpy as np

from feedback_reach_lookahead import (Gate, Lookahead, Target, TIP, WristCommand,
                                       INWARD_X, INWARD_Y, INWARD_HORIZON, MAX_SERVO_Y)


GOAL_Y = INWARD_Y
MAX_UPDATES = 150


@dataclass(frozen=True)
class CarryPlan:
    goal_y: float
    predicted_q60: float
    corrected_q60: float
    corrected_q64: float
    dx: float = 0.


def propose(model, state, accepted, target, gate, *, inward=False):
    """Look for the negative diagonal branch before the first pivot."""
    q = state.q
    axis = accepted.rotation[:, 0]
    heading = np.arctan2(-axis[1], -axis[0])
    gap = np.linalg.norm(target.world_xy - state.tip[:2])
    if not (target.phase == "transport" and .490 <= gap <= .530
            and .001 < target.gap_decrease < .012 and -.19 < target.workspace_y < -.13
            and .49 < heading < .66 and -.20 < q[54] < .15
            and q[60] < -.055 and q[62] < -.68 and -1.10 < q[64] < -.69):
        return None
    assessment = model.assess(state, accepted, target, gate)
    if assessment.baseline is None or assessment.baseline.joints[-1, 4] >= -.030:
        return None
    dx = 0.
    if assessment.proposal is not None and assessment.proposal.tip_y is not None:
        alt = model.predict(state, accepted, target, tip_y=GOAL_Y)
    elif (inward and assessment.reason == "unresolved distal risk"
          and heading > .50 and q[60] < -.14 and q[64] < -.90
          and assessment.baseline.joints[-1, 4] < -.10):
        # The short lateral projection has no solution. Assess whether a
        # shorter reach can recover wrist reserve before turning.
        dx = INWARD_X
        alt = model.predict(state, accepted, target, tip_y=GOAL_Y,
                            horizon=INWARD_HORIZON, inward=True)
    else:
        return None
    primary = (heading > .50 and q[64] < -.75 and assessment.baseline.joints[-1, 4] < -.055)
    # Require a larger corrected reserve when the unmodified prediction
    # lies close to the wrist transition or the approach is shallower.
    required = .030 if primary else .080
    if not (alt.joints[-1, 4] >= required and alt.joints[:, 6].min() > -1.25
            and alt.joints[:, 1].max() < model.hi[1]-.10
            and alt.height.min() > 1.30 and alt.angle.max() < .55
            and np.linalg.norm(alt.lag, axis=1).max() < .045):
        return None
    return CarryPlan(GOAL_Y, float(assessment.baseline.joints[-1, 4]),
                     float(alt.joints[-1, 4]), float(alt.joints[-1, 6]), dx)


class TransportHook:
    def __init__(self, wipe, model):
        self.wipe, self.model, self.previous = wipe, model, wipe._command
        self.plan = None
        self.allow_inward = False
        self.closed = False
        self.count = 0
        self.events = []

    def _finish(self, reason):
        if self.plan is not None and not self.closed:
            self.events.append(dict(tick=self.wipe.diag, event=reason, updates=self.count))
        self.closed = True

    def _target(self, obs, prev, sample):
        w = self.wipe
        if self.closed or w.phase == "verify":
            return None
        if (w.phase != "transport" or w.align is not None or w.pressure is not None
                or w.sides is not None or w.done or w.failed is not None
                or getattr(w, "turning", False)):
            self._finish("left transport")
            return None
        anchor = w.anchor
        if anchor.high is None or len(w.log) < 4:
            return None
        q = obs["joint_pos"]
        if self.plan is None and not (q[60] < -.055 and -1.10 < q[64] < -.69):
            return None
        recent = w.gate.samples[-6:]
        if (not w.armed or sample["tick"] != w.diag or prev[15] >= 0
                or not w.gate.retained() or len(recent) != 6
                or any(not (s["fresh"] and s["aligned"] and s["state"] == "held"
                            and s["tick"] == w.diag-4*i)
                       for i, s in enumerate(reversed(recent)))):
            if self.plan is not None:
                self._finish("grip veto")
            return None
        state = self.model.observe(obs)
        accepted = WristCommand.from_accepted(prev)
        gap = float(np.linalg.norm(w.goal-state.tip[:2]))
        old_y = float(anchor.z["low"][1])
        anchored = (self.allow_inward and
                    abs(float(anchor.z["low"][0])-self.model.workspace[0]) < 1.e-6)
        error = np.linalg.norm(accepted.position-state.wrist[:3, 3])
        angle = np.arccos(np.clip((np.trace(accepted.rotation.T @ state.wrist[:3, :3])-1)/2, -1, 1))
        if (self.plan is not None and self.plan.dx and not anchored):
            self._finish("anchor changed")
            return None
        if (self.count >= MAX_UPDATES or gap <= .120 or not -.19 < old_y < -.13
                or not (.85 < state.load < 1.665 and abs(state.load-anchor.start_load) < .06
                        and state.tip[2] > 1.27 and np.linalg.norm(state.left_tip-state.tip) > .29
                        and state.wrist[1, 3] > -.455 and q[64] > -1.46
                        and error < .085 and angle < .90)):
            if self.plan is not None or gap <= .120:
                self._finish("carry limit")
            return None
        if self.plan is None:
            if w.log[-4][0] != w.diag-16 or w.log[-4][1] != "transport":
                return None
            speed = (float(w.log[-4][2])-gap)/4.
            target = Target("transport", w.goal, anchor.high, old_y, speed)
            gate = Gate(sample["fresh"], sample["aligned"], True, anchor.start_load)
            self.plan = propose(self.model, state, accepted, target, gate, inward=anchored)
            if self.plan is None:
                return None
            self.events.append(dict(tick=w.diag, event="transport", gap=gap, previous_y=old_y,
                                    measured_q60=float(q[60]), **vars(self.plan)))
        # Anchor uses 0.10 * (target - reference tip) before the native
        # learned residual and pivot. Bound this term using the last accepted
        # wrist position and current measured shaft, exactly as Anchor does.
        reference_y = accepted.position[1] - TIP*state.wrist[1, 0]
        goal_y = max(self.plan.goal_y, reference_y - MAX_SERVO_Y/.10)
        return min(old_y, goal_y)

    def command(self, obs, prev, sample):
        goal_y = self._target(obs, prev, sample)
        if goal_y is None:
            return self.previous(obs, prev, sample)
        anchor = self.wipe.anchor
        original = anchor.z
        low = original["low"].copy()
        if self.plan.dx:
            low[0] += self.plan.dx
        low[1] = goal_y
        anchor.z = dict(original, low=low)
        try:
            row = self.previous(obs, prev, sample)
        finally:
            anchor.z = original
        self.count += 1
        if self.wipe.failed is not None or self.wipe.phase != "transport":
            self._finish("native transition")
        return row


def install(wipe, model=None):
    """Install once on a fresh LiveWipe, after the optional reach hook."""
    if hasattr(wipe, "transport_hook") or wipe.pressure is not None or wipe.align is not None:
        raise ValueError("Install once on a fresh LiveWipe")
    if model is None:
        model = getattr(getattr(wipe, "reach_hook", None), "model", None)
    hook = TransportHook(wipe, model if model is not None else Lookahead.from_project("."))
    wipe.transport_hook = hook
    wipe._command = hook.command
    return hook

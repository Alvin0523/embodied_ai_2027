"""Opt-in high alignment hook. Install once after the other LiveWipe wrappers.

Only a retained pre-descent Entry may receive a proposal. The normal policy
runs first on every sample. Its pressure, withdrawal and safety checks still
own all phase changes. The hook has no effect during ordinary transport.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from feedback_reach_lookahead import (
    EntryProgress, Gate, Lookahead, MAX_ROLL, MAX_TRAVEL, Target, WristCommand,
)


class AlignmentHook:
    def __init__(self, wipe, model):
        self.wipe = wipe
        self.model = model
        self.previous = wipe._command
        self.entry = self.origin = self.frame = self.pending = None
        self.roll = self.travel = 0.
        self.closed = False
        self.count = 0
        self.events = []

    def _finish(self, reason):
        if self.entry is not None and not self.closed:
            self.closed = True
            self.events.append(dict(tick=self.wipe.diag, event=reason,
                                    accepted_roll=self.roll, measured_y=self.travel))

    def _sync(self, entry, prev):
        """Account for the accepted roll before the native Pivot runs again."""
        if self.pending is None:
            return
        nominal, limit = self.pending
        self.pending = None
        if entry is not self.entry:
            self._finish("entry changed")
            return
        actual = Rotation.from_quat(prev[10:14])
        delta = (nominal.inv()*actual).as_rotvec()
        # The next Anchor uses its stored orientation. Synchronize it with
        # the actual accepted row, including any clipping by the caller.
        rows = actual.as_matrix()[:2].copy().reshape(-1)
        entry.orientation = entry.orientation.new_tensor(rows)
        if np.linalg.norm(delta[1:]) > .001 or not -.001 <= delta[0] <= limit+.001:
            self._finish("accepted pose changed")
            return
        self.roll = min(MAX_ROLL, self.roll + max(0., float(delta[0])))

    def command(self, obs, prev, sample):
        wipe = self.wipe
        entry = wipe.align
        self._sync(entry, prev)
        row = self.previous(obs, prev, sample)
        if self.closed or entry is None:
            return row
        if (entry is not wipe.align or wipe.phase != "align" or wipe.failed is not None
                or wipe.done or wipe.pressure is not None or wipe.sides is not None
                or getattr(wipe, "turning", False) or entry.halt is not None
                or entry.allowed is not None or entry.high is None):
            self._finish("left high alignment")
            return row
        if (sample["tick"] != wipe.diag or not sample["fresh"] or not sample["aligned"]
                or not wipe.gate.retained() or not entry.log or row.shape != (20,)
                or row[15] >= 0 or np.any(np.abs(row[16:]) > 1.e-6)):
            self._finish("native veto")
            return row
        limit = -.59 if getattr(self.model,'positive_entry',False) else -.65
        if self.entry is None and obs["joint_pos"][54] >= limit:
            return row
        state = self.model.observe(obs)
        if self.entry is not None:
            displacement = self.frame.T @ (state.root - self.origin)
            self.travel = max(self.travel, float(displacement[1]))
            if (entry is not self.entry or self.count >= 24 or self.travel >= MAX_TRAVEL-.0001
                    or abs(displacement[0]) > .015 or displacement[1] < -.002
                    or np.linalg.norm(state.frame-self.frame) > .045):
                self._finish("travel or pose limit")
                return row
        gate = Gate(sample["fresh"], sample["aligned"], wipe.gate.retained(), entry.start_load)
        target = Target("align", np.asarray(entry.first[:2]), entry.high, entry.z["low"][1])
        progress = EntryProgress(self.entry is not None, self.roll, self.travel)
        result = self.model.assess(state, WristCommand.from_accepted(prev), target, gate, progress)
        proposal = result.proposal
        if proposal is None:
            self._finish(result.reason)
            return row
        if self.entry is None:
            self.entry = entry
            self.origin = state.root.copy()
            self.frame = state.frame.copy()
        # Roll is around the proposed shaft. Keep the native wrist position
        # and all grip channels. Body +Y has wheel signs [-,+,+,-].
        out = row.copy()
        current = Rotation.from_quat(row[10:14])
        if proposal.roll > 0.:
            out[10:14] = (current*Rotation.from_rotvec([proposal.roll, 0., 0.])).as_quat()
            self.pending = (current, proposal.roll)
        v = proposal.body_vy
        out[16:] = [-v, v, v, -v]
        self.count += 1
        self.events.append(dict(tick=wipe.diag, event="align", requested_roll=proposal.roll,
                                requested_vy=v, accepted_roll=self.roll, measured_y=self.travel))
        return out


def install(wipe, model=None):
    """Attach only to this new LiveWipe, before the first high alignment."""
    if hasattr(wipe, "reach_hook") or wipe.pressure is not None or wipe.align is not None:
        raise ValueError("Install once on a fresh LiveWipe")
    hook = AlignmentHook(wipe, model if model is not None else Lookahead.from_project("."))
    wipe.reach_hook = hook
    wipe._command = hook.command
    return hook

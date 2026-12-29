"""Shadow-only evidence of a raised sponge grip, one instance per environment.

Sample once per 4-tick control update at 50 Hz, beginning at the close command.
Reset at episode boundaries. Each fresh grasp gets a distinct attempt_id.
No motion, scoring, replay data or learned model is needed here.
"""
from math import isfinite


class SpongeHold:
    """An evidence label for the current observation, never a motion permit.

    Reuse the W12 load, rise, handoff window and loss criteria. Additionally
    require fresh pad alignment throughout the handoff window. This is an
    uncalibrated observation check. It cannot predict a future transport slip.
    """

    STRIDE = 4
    LIFT_M = 0.08
    RAISED_SAMPLES = 6
    LOSS_SAMPLES = 4

    def __init__(self):
        self.reset()

    def reset(self):
        self._attempt = None
        self._tick = None
        self._start_z = None
        self._loaded_once = False
        self._raised = 0
        self._misses = 0
        self._lost = False
        self._label = 'uncertain'

    def status(self, tick):
        """Evidence expires at the next expected sample if no update arrives."""
        if self._tick is None or not 0 <= tick - self._tick < self.STRIDE:
            return 'uncertain'
        return self._label

    def update(self, *, attempt_id, tick, close, gripper, wrist_z, wrist_aligned):
        """Return uncertain, test_lift, held or lost for this update.

        close is the commanded closure boolean. gripper is measured right
        finger angle in radians. wrist_z is measured right EEF height in m.
        wrist_aligned is True for fresh pad-between-jaws evidence, False
        for a mismatch and None for unknown or stale imagery.
        """
        if attempt_id is None or not close:
            self.reset()
            return 'uncertain'
        if self._attempt != attempt_id:
            self.reset()
            self._attempt = attempt_id
        if self._tick is not None and tick <= self._tick:
            self._raised = self._misses = 0
            self._label = 'uncertain'
            return self._label
        if self._tick is not None and tick - self._tick != self.STRIDE:
            self._raised = self._misses = 0
            self._start_z = None
        self._tick = tick
        self._label = 'uncertain'
        if self._lost:
            self._label = 'lost'
        elif not isfinite(gripper) or not isfinite(wrist_z):
            self._raised = self._misses = 0
            self._start_z = None
        else:
            if self._start_z is None:
                self._start_z = wrist_z
            if not 0.85 < gripper < 1.665:
                self._raised = 0
                if self._loaded_once:
                    self._misses += 1
                    if self._misses >= self.LOSS_SAMPLES:
                        self._lost = True
                        self._label = 'lost'
            else:
                self._loaded_once = True
                self._misses = 0
                aligned = wrist_aligned is not None and bool(wrist_aligned)
                raised = wrist_z > self._start_z + self.LIFT_M
                self._raised = self._raised + 1 if aligned and raised else 0
                if aligned:
                    self._label = 'held' if self._raised >= self.RAISED_SAMPLES else 'test_lift'
        return self._label

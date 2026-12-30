"""Observation-only phase supervisor for GalBot. No motion, rewards, or simulator API.

One instance per environment. Observation adapters must distinguish unknown
(None) from False. All predicates must describe the same fresh observation.
Time is measured in 50 Hz simulator ticks, not wall time or model calls.
"""
from dataclasses import dataclass
from enum import Enum
import numpy as np
from typing import Mapping, Optional


class Phase(str, Enum):
    APPROACH = "approach"
    OPEN = "open"
    OLD = "pick_old"
    CARRY = "pack_old"
    SEAT = "verify_old"
    SPONGE = "pick_sponge"
    LIFT = "test_lift"
    WIPE = "wipe"
    CLEAR = "put_down_sponge"
    NEW = "pick_new"
    INSTALL = "install"
    CHECK = "verify_install"
    CLOSE = "close"
    DONE = "done"


FACES = ("floor", "wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos")
# Ordered by protocol. Durations apply to continuous PUBLIC sensor evidence.
# A fresh grasp monitor already checks sustained loading before reporting held.
RULE = {
    Phase.APPROACH: (("base_aligned", "left_handle_aligned", "right_free"), 4),
    Phase.OPEN: (("lid_open", "lid_still", "right_free"), 50),
    Phase.OLD: (("lid_open", "old_identity", "old_held", "prelift_anchor_valid"), 4),
    Phase.CARRY: (("lid_open", "at_tray", "released_from_load", "right_free"), 4),
    Phase.SEAT: (("right_free", "same_tray", "part_inside", "below_rim", "part_still"), 50),
    Phase.SPONGE: (("seating_current", "sponge_identity", "wrist_aligned", "right_free"), 4),
    Phase.LIFT: (("seating_current", "sponge_held"), 4),
    Phase.WIPE: (("lid_open", "sponge_held", "inside_cavity", "face_contact"), 25),
    Phase.CLEAR: (("sponge_released", "right_free", "hand_clear"), 4),
    Phase.NEW: (("lid_open", "new_identity", "new_held"), 4),
    Phase.INSTALL: (("lid_open", "at_anchor", "released_from_load", "right_free"), 4),
    Phase.CHECK: (("lid_open", "right_free", "near_original", "replacement_still"), 50),
    Phase.CLOSE: (("replacement_seated", "hands_clear", "lid_closed", "lid_still"), 50),
}
# A blind retreat or another close after a drop is never the default.
FAILURE = {
    Phase.APPROACH: "realign", Phase.OPEN: "reobserve_hinge",
    Phase.OLD: "reacquire_old_part", Phase.CARRY: "locate_load",
    Phase.SEAT: "inspect_rim", Phase.SPONGE: "recenter_sponge",
    Phase.LIFT: "recheck_pad", Phase.WIPE: "recheck_contact",
    Phase.CLEAR: "check_clearance", Phase.NEW: "reacquire_replacement",
    Phase.INSTALL: "locate_load", Phase.CHECK: "inspect_installation",
    Phase.CLOSE: "check_rebound",
}


@dataclass(frozen=True)
class Sample:
    """frame is an adapter freshness serial, never synthesized from stale RGB.
    Sensors have different update rates. A serial advances only when the
    required evidence has a new sample. Ticks advance on accepted steps.
    """
    episode: int
    attempt: int
    tick: int
    frame: int
    evidence: Mapping[str, Optional[bool]]
    face: Optional[str] = None

    def __post_init__(self):
        flags = {}
        for k, v in self.evidence.items():
            if v is not None and not isinstance(v, (bool, np.bool_)):
                raise TypeError(f"expected True, False or None for {k}")
            flags[k] = bool(v) if v is not None else None
        object.__setattr__(self, "evidence", flags)


@dataclass(frozen=True)
class Decision:
    phase: Phase
    attempt: int
    result: str
    reason: str
    flush: bool


class Supervisor:
    """Produces shadow decisions only. A recovery request needs an external skill.

    Retry resumes the same verification with a new attempt. Failures needing a
    new object search or a new grasp during transport are blocked until there
    is a separately validated recovery skill. Completed faces are per episode.
    """
    def __init__(self):
        self.episode = -1
        self.reset()

    def reset(self):
        self.episode += 1
        self.phase = Phase.APPROACH
        self.attempt = 0
        self.retries = 0
        self.tick = self.frame = self.since = None
        self.wait_started = self.pending_since = self.release = None
        self.last_tick = None
        self.faces = set()
        self.face = None
        self.anchor_attempt = None
        self.blocked = self.pending = None

    def _decision(self, result, reason, flush=False):
        return Decision(self.phase, self.attempt, result, reason, flush)

    def _clear_streak(self):
        self.since = self.face = None

    def _stop(self, reason):
        self._clear_streak()
        self.blocked = reason
        return self._decision("hold", reason, True)

    def _recover(self, reason):
        self._clear_streak()
        if self.retries >= 1:
            return self._stop("retry_budget_exhausted/" + reason)
        self.pending = reason
        self.pending_since = self.last_tick
        return self._decision("inspect", reason, True)

    def inspected(self, episode, attempt, tick):
        """Acknowledge a completed inspection, without claiming task progress."""
        if (episode, attempt) != (self.episode, self.attempt) or not self.pending or self.blocked:
            raise ValueError("no matching pending inspection")
        if tick <= self.pending_since or tick < self.last_tick or tick - self.pending_since >= 150:
            raise ValueError("invalid or expired inspection")
        self.last_tick = tick - 1
        self.pending = self.pending_since = None
        self.retries += 1
        self.attempt += 1
        self.wait_started = self.release = None
        self._clear_streak()

    def update(self, x: Sample):
        if (x.episode, x.attempt) != (self.episode, self.attempt):
            return self._decision("discard", "wrong_episode_or_attempt", True)
        if self.blocked:
            return self._decision("hold", self.blocked, True)
        if self.phase == Phase.DONE:
            return self._decision("done", "all_phases")
        p = self.phase
        e = x.evidence
        if x.tick < 0 or self.last_tick is not None and x.tick <= self.last_tick:
            self._clear_streak()
            return self._decision("discard", "out_of_order", True)
        self.last_tick = x.tick
        # Fresh proprioception can invalidate a hold even on a repeated camera
        # frame, during inspection, or when a visual estimate still says held.
        if e.get("load_lost") and p in (Phase.CARRY, Phase.LIFT, Phase.WIPE, Phase.CLEAR, Phase.INSTALL):
            return self._stop("lost_load_relocalize_before_motion")
        requires_lid = p in (Phase.OLD, Phase.CARRY, Phase.WIPE, Phase.NEW, Phase.INSTALL, Phase.CHECK)
        needs_seat = p in (Phase.SPONGE, Phase.LIFT)
        if requires_lid and e.get("lid_open") is False:
            return self._stop("lid_obstructed")
        if needs_seat and e.get("seating_current") is False:
            return self._stop("prior_placement_revoked")
        if self.pending:
            if x.tick - self.pending_since >= 150:
                return self._stop("inspection_timed_out")
            return self._decision("inspect", self.pending, True)
        if e.get("failure_confirmed"):
            return self._recover(FAILURE[p])
        if x.frame < 0 or (self.frame is not None and x.frame <= self.frame):
            self._clear_streak()
            self.release = None
            if self.wait_started is None:
                self.wait_started = x.tick
            if x.tick - self.wait_started >= 150:
                return self._recover("refresh_sensors")
            return self._decision("discard", "stale_observation", True)
        if self.tick is not None and x.tick - self.tick > 4:
            self._clear_streak()
            self.release = None
        self.tick, self.frame = x.tick, x.frame
        keys, required = RULE[p]
        missing = [k for k in keys if e.get(k) is not True]
        # An intentional release from the current load is a one-sample event.
        # Allow finger opening and hand withdrawal to lag by up to 1 second.
        # Invalidate on lost target, fresh grasp, gap or clearance reversal.
        edge = {Phase.CARRY: "released_from_load", Phase.INSTALL: "released_from_load",
                Phase.CLEAR: "sponge_released"}.get(p)
        if edge:
            bad_target = any(k not in (edge, "right_free", "hand_clear") for k in missing)
            if bad_target or e.get("regrasp") or (self.since is not None and
                    (not e.get("right_free") or (p == Phase.CLEAR and not e.get("hand_clear")))):
                self.release = None
                if edge not in missing:
                    missing.append(edge)
            elif e.get(edge):
                self.release = x.tick
            elif self.release is not None and x.tick - self.release <= 50:
                missing.remove(edge)
        revoked = ((requires_lid and e.get("lid_open") is not True) or
                   (needs_seat and e.get("seating_current") is not True) or
                   (p == Phase.WIPE and e.get("sponge_held") is not True) or
                   (p == Phase.CLOSE and (not e.get("replacement_seated") or not e.get("hands_clear"))))
        if revoked or e.get("awaiting_verdict"):
            if self.wait_started is None:
                self.wait_started = x.tick
            if x.tick - self.wait_started >= 150:
                return self._recover(FAILURE[p])
        else:
            self.wait_started = None
        if p == Phase.WIPE:
            if x.face not in FACES or x.face in self.faces:
                missing.append("unverified_face")
            if self.face != x.face:
                self._clear_streak()
            self.face = x.face
        if missing:
            self._clear_streak()
            return self._decision("wait", ",".join(missing), bool(revoked))
        if self.since is None:
            self.since = x.tick
        if x.tick - self.since < required:
            return self._decision("wait", "insufficient_duration")
        if p == Phase.OLD:
            self.anchor_attempt = x.attempt
        if p == Phase.WIPE:
            self.faces.add(x.face)
        self._clear_streak()
        self.retries = 0
        self.attempt += 1
        self.wait_started = self.release = None
        if p != Phase.WIPE or len(self.faces) == len(FACES):
            self.phase = list(Phase)[list(Phase).index(p) + 1]
        return self._decision("advance", x.face if p == Phase.WIPE else p.value, True)

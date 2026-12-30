"""Hybrid backend for the official batched client.

No evaluator, rollout, scene identifier, previous decisions, or score is
provided to the policy. Each new state gets its own independent live chain.
The backbone and immutable inference weights are reused across those states.
"""
from __future__ import annotations

import copy
import json
import random
import threading
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Profile:
    wall: str = "corridor"
    lift: str | None = None
    insertion: str | None = None
    turn: str = "roll_early"
    park: str | bool = False
    approach_planner: str | None = None
    return_margin: bool = False
    hand_guard: bool = False
    verify_trend: bool = False
    verify_again: bool = False
    late_verification: bool = False
    positive_entry: bool = False
    release_guard: str | None = None
    reach_forecast: bool = False
    transport_forecast: bool = False
    brake_margin: bool = False
    surface_checks: bool = False
    wrist_response: bool = False
    early_descent: bool = False
    review_slide: bool = False
    settle_retry: bool = False
    inward_reach: bool = False
    withdraw_progress: bool = False
    seat_rebound: bool = False
    verify_unload: bool = False
    finger_clearance: bool = False
    retry_after_pressure: bool = False
    free_roll: bool = False
    calibrated_retry: bool = False
    settle_entry: bool = False
    supported_clearance: bool = False
    post_release: bool = False
    soft_mount: bool = False
    shift_approach: bool = False
    grip_alignment: bool = False
    glide: bool = False
    preshape: bool = False
    landing: bool = False
    touch_feedback: bool = False
    expert_descent: bool = False
    placement_envelope: bool = False
    opening_damping: bool = False
    focus_lid: bool = False
    shear_check: bool = False
    final_support: bool = False
    wall_pivot: bool = False

    def __post_init__(self):
        if self.wall not in ("corridor", "retain", "edge", "incline", "withdraw", "relief", "bridge", "egress",
                              "reserve", "combine", "margin", "pivot", "center", "balance", "coordinated", "travel", "repress","supported","verified","motion","soft_load", "travel_retry", "pressure_window", "responsive", "floor"):
            raise ValueError("unrecognized wipe configuration")
        if self.turn not in ("roll_early", "align_track") or not (self.park is False or self.park in ("stance","advance")):
            raise ValueError("unknown posture controller")
        if self.approach_planner not in (None,"grasp","center","place","pocket"):
            raise ValueError("unknown reach planner")
        if not all(type(v) is bool for v in (self.return_margin,self.hand_guard,self.verify_trend,self.verify_again,self.late_verification,self.positive_entry,self.reach_forecast,self.transport_forecast,self.brake_margin,self.surface_checks,self.wrist_response,self.early_descent,self.review_slide,self.settle_retry,self.inward_reach,self.withdraw_progress,self.seat_rebound,self.verify_unload,self.finger_clearance,self.retry_after_pressure,self.free_roll,self.calibrated_retry,self.settle_entry,self.supported_clearance,self.post_release,self.soft_mount,self.shift_approach,self.grip_alignment,self.glide,self.preshape,self.landing,self.touch_feedback,self.expert_descent,self.placement_envelope,self.opening_damping,self.focus_lid,self.shear_check,self.final_support,self.wall_pivot)):
            raise ValueError("boolean options required")
        if self.preshape and self.approach_planner!='pocket':
            raise ValueError('open-hand correction requires a calibrated sponge approach')
        if (self.wrist_response or self.early_descent) and self.wall not in ("coordinated","travel","repress","supported","verified","motion","soft_load","travel_retry","pressure_window","responsive"):
            raise ValueError("wrist feedback needs a confirmed plateau")
        if self.settle_retry and (not self.wrist_response or self.wall not in ("verified","motion","soft_load")):
            raise ValueError("settling correction requires wrist and linkage checks")
        if self.wall_pivot and not self.shear_check:
            raise ValueError("unloaded wall-tangent pivot needs a folded pad slide")
        if self.final_support and not (self.wall=='repress' and self.surface_checks and
                                       self.wrist_response and self.release_guard=='clear'):
            raise ValueError("final support requires the re-press wrist and clearance checks")
        if self.shear_check and (not self.surface_checks or self.wall!="verified" or
                                     self.review_slide or self.free_roll or self.finger_clearance):
            raise ValueError("folded pad check requires an isolated verified retry")
        if self.review_slide and (not self.surface_checks or self.wall not in ("supported","verified","motion","soft_load")):
            raise ValueError("slide confirmation requires protected surface recovery")
        if self.surface_checks and self.wall not in ("repress","supported","verified","motion","soft_load","travel_retry","responsive"):
            raise ValueError("surface recovery requires the single retry controller")
        if self.late_verification and not self.verify_again:
            raise ValueError('late verification requires a trend-veto review')
        if self.positive_entry and not self.reach_forecast:
            raise ValueError('additional wrist assessment needs reach forecasting')
        if self.verify_again and not self.verify_trend:
            raise ValueError('renewal requires the camera trend check')
        if self.release_guard not in (None,"pressure","rebound","both","early","clear","probe","probe_clear","unwind_only","unwind","intent"):
            raise ValueError("unrecognized release check")
        if self.release_guard and self.insertion != "reactive":
            raise ValueError("release checks require reactive placement")
        if self.opening_damping and (self.insertion!='reactive' or self.release_guard not in ('unwind','clear')
                                    or self.post_release or self.soft_mount or self.landing
                                    or self.expert_descent or self.placement_envelope):
            raise ValueError("opening feedback requires isolated load and clearance checks")
        if self.placement_envelope and (self.expert_descent or self.landing or self.soft_mount):
            raise ValueError("test the tracking envelope independently")
        if self.expert_descent and (self.landing or self.soft_mount):
            raise ValueError("choose only one adaptive descent")
        if (self.post_release or self.soft_mount or self.landing or self.expert_descent or self.placement_envelope) and not (self.release_guard=='unwind' and self.insertion=='reactive'):
            raise ValueError("post-release recovery needs measured installation and release")
        if ((self.free_roll or (self.calibrated_retry and not self.final_support) or
             self.settle_entry or self.supported_clearance or self.shift_approach or
             self.grip_alignment or self.glide) and
                not (self.wall=="verified" and self.surface_checks and self.wrist_response)):
            raise ValueError("calibrated wall recovery needs wrist and finger feedback")
        if self.touch_feedback and not (self.calibrated_retry and self.retry_after_pressure):
            raise ValueError("touch checks require calibrated wrist and measured pressure withdrawal")
        if self.retry_after_pressure and not (self.surface_checks and self.wrist_response
                                               and self.wall=="verified"):
            raise ValueError("pressure recovery needs verified wrist and finger feedback")
        if self.finger_clearance and not (self.surface_checks and self.wall=="verified"):
            raise ValueError("unloaded pitch needs protected contact and verified finger sensing")
        if self.verify_unload and not (self.wrist_response and self.settle_retry and
                                       self.wall in ('verified','motion','soft_load')):
            raise ValueError("unload corroboration needs measured grip and retry alignment")
        if self.seat_rebound and not (self.verify_again and self.verify_trend):
            raise ValueError("rebound needs visual trend and rechecking")
        if self.inward_reach and not self.transport_forecast:
            raise ValueError("shorter reach needs loaded wrist forecast")
        if self.withdraw_progress and self.wall not in ('verified','motion','soft_load'):
            raise ValueError("additional withdrawal time needs protected contact")
        if (self.reach_forecast or self.transport_forecast) and self.turn != "align_track":
            raise ValueError("reach forecast requires tracked turns")
        if self.lift not in (None, "height", "limited", "gentle", "pose", "adaptive"):
            raise ValueError("unrecognized lift configuration")
        if self.insertion not in (None, "balance", "mount", "level", "consensus", "flat", "unload", "coupled", "momentum", "flexible", "reactive"):
            raise ValueError("unrecognized installation configuration")


def _base():
    """Build the shared pre-episode model. No evaluation fixture is required."""
    from packing_live import TestedPlacement
    from additional_lid import MoreViews
    from mv_pick import pickup
    from finish_policy import Specialist
    from rim_follow import RimRelease, VisualFinish
    from sponge_follow import Sponge
    from packing_continuity import ContinuousSeat

    root = Path("out/approach-study/confirm/fit/0-85260")
    step = json.loads((root / "ready.json").read_text())["step"]
    m = TestedPlacement(0, step, checkpoint_dir=root)
    m.hide = True
    m.enable("fusion2", "retain1", True)
    m.pack_mode = "original"
    m.wrist = pickup("direct")
    m.guard = MoreViews()
    m.guard.min_quiet = 10
    m.guard.min_mean = .76
    m.configure(2, 1.66, .080, True)
    m.finish = Specialist(3)
    m.finish.enable_next = m.use_descent = True
    m.finish.seat = ContinuousSeat(False)
    m.finish.sponge = Sponge(True, True)
    m.finish.sponge.confirm_wrist = True
    m.drop_gate = RimRelease()
    m.rim = VisualFinish(True, False)
    return m


def _activate(m, profile):
    """Bind live handlers after cloning. Their closures must belong to one robot."""
    from intent_recenter import Recenter
    from feedback_memory import install as memory
    from feedback_occlusion import install as track
    from hybrid_lid import install as lid
    from feedback_live import WristFeedback
    from hybrid_open import Refine
    from feedback_field import Field
    from hybrid_confirm import install as confirm
    from feedback_seat_live import install as seat
    from hybrid_chain import Chain

    m.wrist = Recenter(m.wrist)
    memory(m, "calibrated")
    track(m, False)
    lid(m)
    if profile.focus_lid:
        m.guard.enable_focus()
    m.wrist = WristFeedback(m.wrist, False)
    m.spatial = Refine(m.spatial, "project")
    m.spatial = Field(m.spatial, 0, 16, .0)
    confirm(m, "confirm")
    if profile.lift:
        m.finish.lift_mode = profile.lift
    m.finish.preshape = profile.preshape
    if profile.approach_planner:
        m.finish.approach_planner = profile.approach_planner
    check = seat(m, True)
    if profile.verify_trend:
        check.watch = True
        check.renewal = profile.verify_again
        check.check_late = profile.late_verification
        if profile.seat_rebound:
            from feedback_seat_live import Rebound
            check.rebound = Rebound()
    c = Chain(m, retry=True, turn=profile.turn, park=profile.park, late=True, ring=True)
    c.later.margin = profile.return_margin
    c.later.hand_guard = profile.hand_guard
    c.later.insertion = profile.insertion
    c.later.release_guard = profile.release_guard
    c.later.brake_margin = profile.brake_margin
    c.later.post_release = profile.post_release
    c.later.soft_mount = profile.soft_mount
    c.later.landing = profile.landing
    c.later.expert_descent = profile.expert_descent
    c.later.placement_envelope = profile.placement_envelope
    c.later.opening_damping = profile.opening_damping
    c.reach_forecast = profile.reach_forecast
    c.positive_entry = profile.positive_entry
    c.transport_forecast = profile.transport_forecast
    c.inward_reach = profile.inward_reach
    c.withdraw_progress = profile.withdraw_progress
    c.wallctl = profile.wall
    c.surface_checks = profile.surface_checks
    c.wrist_response = profile.wrist_response
    c.early_descent = profile.early_descent
    c.review_slide = profile.review_slide
    c.shear_check = profile.shear_check
    c.final_support = profile.final_support
    c.wall_pivot = profile.wall_pivot
    c.settle_retry = profile.settle_retry
    c.verify_unload = profile.verify_unload
    c.finger_clearance = profile.finger_clearance
    c.free_roll = profile.free_roll
    c.calibrated_retry = profile.calibrated_retry
    c.settle_entry = profile.settle_entry
    c.supported_clearance = profile.supported_clearance
    c.shift_approach = profile.shift_approach
    c.grip_alignment = profile.grip_alignment
    c.glide = profile.glide
    c.retry_after_pressure = profile.retry_after_pressure
    c.touch_feedback = profile.touch_feedback
    return c


def _weights(template):
    """Share only the GR00T object, tensors and frozen model objects.

    Mutable lists, dictionaries and tracker instances use independent copies.
    Build this memo before the first live observation, then copy the memo on
    each clone to prevent a previous episode from becoming a copy source.
    """
    import torch
    memo = {id(template.m): template.m}
    seen = set()

    def visit(v):
        k = id(v)
        if k in memo or k in seen:
            return
        seen.add(k)
        if isinstance(v, torch.nn.Module):
            if v.training:
                raise RuntimeError("training mode module found in evaluation")
            memo[k] = v
        elif isinstance(v, torch.Tensor):
            # Only tensors within read-only trained parameter sets are shared.
            if v.numel() >= 65536:
                memo[k] = v
        elif isinstance(v, dict):
            for a in v.values():
                visit(a)
        elif isinstance(v, (tuple, list)):
            for a in v:
                visit(a)
        elif hasattr(v, "__dict__") and not isinstance(v, type) and not callable(v):
            for a in vars(v).values():
                visit(a)
    visit(template)
    return memo


class Factory:
    def __init__(self, profile):
        self.profile = profile
        self.template = _base()
        self.memo = _weights(self.template)

    def __call__(self):
        return _activate(copy.deepcopy(self.template, self.memo.copy()), self.profile)


class _Stream:
    """Independent inference RNG state for each environment."""
    def __init__(self, seed):
        import torch
        self.py = random.Random(seed).getstate()
        self.numpy = np.random.RandomState(seed).get_state()
        self.cpu = torch.Generator().manual_seed(seed).get_state()
        self.device = (torch.Generator(device="cuda").manual_seed(seed).get_state()
                       if torch.cuda.is_available() else None)

    def call(self, fn, *args):
        import torch
        py, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
        gpu = torch.cuda.get_rng_state() if self.device is not None else None
        try:
            random.setstate(self.py)
            np.random.set_state(self.numpy)
            torch.set_rng_state(self.cpu)
            if self.device is not None:
                torch.cuda.set_rng_state(self.device)
            value = fn(*args)
            self.py, self.numpy, self.cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
            if self.device is not None:
                self.device = torch.cuda.get_rng_state()
            return value
        finally:
            random.setstate(py)
            np.random.set_state(numpy)
            torch.set_rng_state(cpu)
            if gpu is not None:
                torch.cuda.set_rng_state(gpu)


class Hybrid:
    """Exactly four actions per policy observation, with episode-local guards."""
    def __init__(self, profile=None, *, seed=3981, factory=None):
        if not 0 <= seed < 2**31:
            raise ValueError("invalid model RNG seed")
        self.seed = seed
        self.factory = factory
        self.lock = threading.Lock()
        if self.factory is None:
            from night_chain import seed_all
            seed_all(seed, live=True)
            self.factory = Factory(profile or Profile())

    def predict(self, obs, states):
        from .actions import accepted
        if not 1 <= len(states) <= 27 or len(set(map(id, states))) != len(states):
            raise ValueError("expected a distinct state for each active row")
        if not obs or any(len(x) != len(states) for x in obs.values()):
            raise ValueError("observation batch and states differ")
        plans = []
        with self.lock:
            for i, state in enumerate(states):
                if "agent" not in state:
                    if state:
                        raise ValueError("unexpected preexisting state")
                    agent = self.factory()
                    state.update(agent=agent, stream=_Stream(self.seed))
                agent = state["agent"]
                # Once a guard has stopped the robot, hold the last pose
                # without recording another 45,000 redundant commands.
                if "hold" in state:
                    plans.append(state["hold"])
                    continue
                row = {k: v[i] for k, v in obs.items()}
                try:
                    plan = state["stream"].call(agent.predict, row)
                except ValueError as exc:
                    # A failed dual-arm pose consistency check for one slot
                    # must not discard healthy peers' already computed steps.
                    # A fresh prediction is only requested after its previous
                    # four actions have been consumed by the Session.
                    if str(exc) not in ("inconsistent dual-arm public frame",
                                        "Inconsistent public wrist frames") or "last" not in state:
                        raise
                    plan = np.repeat(state["last"][None], 4, axis=0)
                    plan[:, 16:] = 0.
                    agent.block = dict(tick=state["issued"], reason=str(exc))
                    print("Stopping one affected environment", agent.block, flush=True)
                plan = np.ascontiguousarray(plan, dtype=np.float32)
                if plan.shape != (4, 20):
                    raise ValueError("expected one 4x20 action chunk")
                accepted(plan)
                state["last"] = plan[-1].copy()
                state["issued"] = state.get("issued", 0) + len(plan)
                if getattr(agent, "block", None) is not None:
                    if np.any(plan[:, 16:]) or not np.array_equal(plan, np.repeat(plan[:1], 4, axis=0)):
                        raise ValueError("stopped controller returned a moving command")
                    state["hold"] = plan.copy()
                plans.append(plan)
        return np.stack(plans)

"""Live W12 transport and public feedback after a verified raised sponge grip.

Only the current observations, this episode's accepted command and measured
grasp state enter the controller. Each call returns four 50 Hz commands.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from geometry import decode, fk
from wipe_anchor import Anchor
from wipe_tilt import Pivot
from night_wipe_policy import Lower
from night_wipe_faces import Faces


def make_anchor(seed=0):
    """W12 working zone. Observe the original part grip before transport."""
    anchor = Anchor("onpolicy", seed, clearance=1.3897413389454902, zone="right")
    anchor.pivot = Pivot("right")
    anchor.local_low = anchor.dwell = anchor.unload_enabled = True
    anchor.min_samples = 6
    return anchor


def _measured(obs):
    q = torch.as_tensor(obs["joint_pos"])
    wrist = fk(q[None])[0, 0].numpy()
    tcp = Rotation.from_quat(np.asarray(obs["eef_quat"])).as_matrix()
    frames = (tcp * [1., -1., -1.]) @ wrist[:, :3, :3].swapaxes(-1, -2)
    ee = np.asarray(obs["eef_pos"])
    roots = ee - (frames @ wrist[:, :3, 3:])[:, :, 0]
    tips = ee - .21 * tcp[:, :, 0]
    disagreement = max(np.linalg.norm(roots[1] - roots[0]), np.linalg.norm(frames[1] - frames[0]))
    if not np.isfinite(np.r_[roots.ravel(), tips.ravel(), frames.ravel()]).all() or disagreement > .008:
        raise ValueError("inconsistent dual-arm public frame")
    return tips, wrist[1, :3, 3], roots.mean(0), frames[1]


def remember(anchor, obs):
    """Call immediately before anchor.observe on each candidate interior close."""
    tips, _, _, frame = _measured(obs)
    anchor.interior = tips[1].copy()
    anchor.interior_frame = frame.copy()


def _fresh(sample):
    return bool(sample["fresh"] and sample["aligned"] and .85 < sample["angle"] < 1.665)


class _Transport:
    """Use the same two fitted residual heads on the caller's frozen GR00T tokens."""

    def __init__(self, backbone):
        from wipe_fit import Net, W, projection
        self.backbone = backbone
        self.proj = projection()
        self.heads = []
        for index in (0, 1):
            z = torch.load(W / "models" / f"{index}.pt", weights_only=True, map_location="cpu")
            if z["info"]["mode"] != 0:
                raise ValueError("expected the W12 residual heads")
            net = Net()
            net.load_state_dict(z["net"])
            self.heads.append((net.eval(), z))

    @torch.inference_mode()
    def predict(self, obs, prev, age, anchor):
        from wipe_fit import state, visual, inputs
        from joint_features import CAMS
        from live_model import wheels
        raw = torch.as_tensor(obs["joint_pos"]).float()[None]
        last = torch.as_tensor(prev).float()[None]
        features = self.backbone.build({key: obs[key][None] for key in CAMS}, raw)
        device = features["vl"].device
        if self.proj.device != device:
            self.proj = self.proj.to(device)
            for net, _ in self.heads:
                net.to(device)
        v = visual(features["vl"], features["image"], self.proj).cpu()
        arm = state(raw, last)
        # The learned input is time since this measured grasp, in 50 Hz samples.
        x = inputs(arm, v, torch.tensor([float(age)]))
        ref = arm[:, 18:36]
        proposed = []
        for net, z in self.heads:
            batch = ((x - z["mx"]) / z["sx"]).clamp(-5, 5).to(device)
            pred = net(batch)[0].cpu() * z["sy"] + z["my"]
            pred[:, :18] += ref
            proposed.append(pred)
        y = torch.stack(proposed).mean(0)
        cap = z["cap"]
        y[:, :18] = ref + torch.clamp(y[:, :18] - ref, -cap, cap)
        vel = torch.clamp(y[:, 18:], -z["vel"], z["vel"])
        vel = torch.where(vel.abs() < .013, 0., vel)
        anchor.correct(obs, ref, cap, y, vel)
        hand = last[:, 14:16].sign().repeat(4, 1)
        hand[:, 1] = -1.
        result = decode(torch.cat([y[:, :18], hand, wheels(vel)], 1), None, "absolute6")
        return result[0].numpy().copy()


class _Pressure:
    """Retain the measured approach-axis command through floor and near wall."""
    stop = Lower.stop
    begin = Lower.begin
    _advance = Lower.advance

    def __init__(self, anchor, gate, frame, sample, point, local, obs):
        self.mode = "direct"
        self.origin = anchor.interior
        self.basis = anchor.interior_frame
        self.offset = np.asarray(anchor.offset)
        self.floor_local = float(anchor.low)
        self.rate = float(anchor.rate)
        self.gate = gate
        self.halt = self.reason = self.lost = None
        self.down = self.touch = self.lift = self.clear = self.wall = self.wall_touch = None
        self.cut = self.missing = self.still = self.good = 0
        self.press = self.retry = self.age = 0
        self.begin(0, point, local, frame, obs)

    def step(self, point, local, frame, target, sample):
        t = self.age
        self.age += 4
        lag = frame @ (local - target)
        compressed = (_fresh(sample) and lag[2] > self.rate
                      and abs(sample["angle"] - self.load) < .085
                      and abs(point[2] - self.floor) < .12)
        if self.phase == "seat":
            self.press = self.press + 1 if compressed else 0
            # Dwell longer only when enough repeated load estimates remain valid.
            if self.press >= getattr(self,"press_min",6):
                self.phase = "lift"
                self.lift = t
        # Recenter inside the lip only after actually relieving an obstruction.
        if (self.phase == "relieve" and point[2] > self.early + .055 and self.retry == 0
                and self.gate.retained() and _fresh(sample)):
            d = self.goal - self.origin[:2]
            self.column = self.goal - .032 * d / max(.10, np.linalg.norm(d))
            self.phase = "center"
            self.cut = t
            self.initial = point.copy()
            self.still = self.good = 0
            self.retry += 1
        result = self._advance(t, point, local, frame, target, sample)
        if self.touch == t:
            self.press = int(compressed)
        return result


class _Sides:
    """Continue only after actual floor unload and an observed near-wall withdrawal."""
    stop = Faces.stop
    start = Faces.start
    withdraw = Faces.withdraw
    align = Faces.align
    advance = Faces.advance

    def __init__(self, pressure, gate, tips, root, frame, order):
        self.fit = json.loads(Path("out/recheck/night-faces/fit.json").read_text())["summary"]
        self.order = list(order)
        self.gate = gate
        self.origin = pressure.origin
        self.rate = pressure.rate
        self.floor = pressure.bottom
        self.root = self.last_body = self.base0 = root.copy()
        self.frame = self.frame0 = frame.copy()
        self.left = self.left0 = tips[0].copy()
        self.last = tips[1].copy()
        self.height = float(np.clip(root[2] + np.median([self.fit[n]["local"][1][2] for n in order]),
                                    self.last[2], self.last[2] + .032))
        self.load = gate.samples[-1]["angle"]
        self.faces = []
        self.halt = self.lost = self.reason = self.lift = self.finished = None
        self.age = self.stage = self.missing = self.good = self.disagree = 0
        self.v = np.zeros(2)
        self.max_body = 0.
        self.phase = "clear_x"
        self.inner = self.origin[:2] + np.array([.155, -.18])

    def step(self, tips, local, root, frame, target, sample):
        self.root, self.frame, self.left = root, frame, tips[0]
        out = self.advance(self.age, tips[1], local, target, sample)
        self.age += 4
        x, y = self.v
        return out, np.array([x - y, x + y, x + y, x - y])

class LiveWipe:
    """Drop-in four-tick continuation for the live Chain at a raised grasp."""

    def __init__(self, backbone, anchor, close, cmd, history, gate=None, *,
                 order=("y_neg", "x_neg", "y_pos")):
        if not cmd or len(cmd) != len(history) or len(cmd) * 4 <= close:
            raise ValueError("expected synchronized commands and measured grip history")
        if not hasattr(anchor, "interior") or anchor.grips != 2 or anchor.first is None:
            raise ValueError("remember the confirmed old-part interior before both grasps")
        if sorted(order) not in ([], ["x_neg", "y_neg", "y_pos"]):
            raise ValueError("expected all three remaining sides, or an empty tuple")
        self.backbone, self.anchor = backbone, anchor
        self.close, self.cmd, self.history = close, cmd, history
        self.order = order
        self.gate = gate
        if gate is None:
            from frontier_wipe import GripGate
            self.gate = GripGate(close)
            for i in range(close // 4, len(history)):
                g, z = history[i]
                self.gate.hold.update(attempt_id=1, tick=4*i, close=True,
                                      gripper=g, wrist_z=z, wrist_aligned=None)
        if self.gate.close != close:
            raise ValueError("grip gate belongs to another acquisition")
        self.cut = 4 * len(cmd)
        self.grasp_age = self.cut - close
        self.transport = self.align = self.pressure = self.sides = None
        self.done = self.armed = False
        self.failed = self.reason = None
        self.phase = "verify"
        self.events, self.log = [], []
        self.missing = self.verifying = self.stable = self.settled = 0
        self.last = self.last_root = None
        self.goal = np.asarray(anchor.first[:2]).copy()
        self.inset = self.goal.copy()
        self.inset[1] = max(self.inset[1], anchor.interior[1] - .09)
        self.inset_delta = float(self.inset[1] - self.goal[1])
        self.diag = self.cut

    @property
    def stage(self):
        return self.phase

    def _stage(self, phase):
        if self.phase != phase:
            self.phase = phase
            self.events.append(dict(tick=self.diag, phase=phase))

    def _fail(self, reason):
        if self.failed is None:
            self.failed = self.diag
            self.reason = reason
            self._stage("stopped")
            self.events[-1]["reason"] = reason

    def _alignment(self):
        from evening_wipe_entry import Entry
        self.align = Entry("inset")
        self.align.gate = self.gate
        self.align.first = np.array(self.anchor.first, copy=True)
        self.align.first[:2] = self.inset
        self.align.last, self.align.grips = True, 2
        self._stage("align")

    def _command(self, obs, prev, sample):
        hold = np.array(prev, dtype=np.float32, copy=True)
        hold[15] = -1.
        hold[16:] = 0.
        if self.failed is not None or self.done:
            return hold
        tips, local, root, frame = _measured(obs)
        point = tips[1]
        displacement = np.inf if self.last is None else np.linalg.norm(point - self.last)
        self.last = point.copy()
        if self.last_root is not None and np.linalg.norm(root - self.last_root) > .070:
            self._fail("inconsistent observed base displacement")
            return hold
        self.last_root = root.copy()
        distance = float(np.linalg.norm(self.goal - point[:2]))
        residual = float(np.linalg.norm(self.inset - point[:2]))
        height = float(point[2] - root[2] - self.anchor.low)
        self.log.append([self.diag, self.phase, distance, residual, height,
                         sample["angle"], bool(sample["aligned"]), sample["state"]])
        if sample["state"] == "lost":
            self._fail("lost measured sponge grip")
            return hold
        fresh = _fresh(sample)
        if not self.armed:
            self.verifying += 1
            if self.gate.retained() and fresh:
                self.armed = True
                self._stage("transport")
            elif self.verifying >= 18:
                self._fail("no fresh raised grip")
            if not self.armed:
                return hold
        self.missing = 0 if fresh else self.missing + 1
        if self.missing >= 4:
            self._fail("lost wrist alignment or jaw load")
            return hold
        if self.sides is not None:
            side = self.sides
            hold[7:10], hold[16:] = side.step(tips, local, root, frame, hold[7:10].copy(), sample)
            self._stage("sides_" + side.phase)
            if side.halt is not None:
                self._fail(side.reason)
            elif side.phase == "finished":
                self.done = True
                self._stage("finished")
            return hold
        if self.pressure is None:
            if not fresh:
                return hold
            if self.diag-self.cut>1520:
                self._fail("wrist did not reach the chamber within the transport window")
                return hold
            if self.diag-self.cut>360 and len(self.log)>=60:
                earlier=self.log[-60]
                stuck=(earlier[2]-distance < .012 and distance>.25
                       and np.linalg.norm(local-prev[7:10])>.115)
                if stuck:
                    self._fail("transport stalled with large measured wrist error")
                    return hold
            if self.align is None and distance <= .120 and self.inset_delta > .012:
                self._alignment()
            if self.align is None:
                ready = residual < .030 and .30 < height < .55
                if not ready and distance < .09 and height < .345:
                    self._alignment()
            if self.align is not None:
                steady = residual < .008 and displacement < .0028 and .30 < height < .55
                self.stable = self.stable + 1 if steady else 0
                ready = self.stable >= 6
            if ready and self.gate.retained():
                self.pressure = _Pressure(self.anchor, self.gate, frame, sample, point, local, obs)
                if not self.pressure.armed:
                    self._fail("unverified above-rim handoff")
                    return hold
                self._stage("center")
            else:
                if ready:
                    return hold
                if self.transport is None:
                    self.transport = _Transport(self.backbone)
                guide = self.align if self.align is not None else self.anchor
                out = self.transport.predict(obs, prev, self.grasp_age, guide)
                if self.align is not None and self.align.halt is not None:
                    self._fail(self.align.reason)
                    return hold
                return out
        pressure = self.pressure
        hold[7:10] = pressure.step(point, local, frame, hold[7:10].copy(), sample)
        self._stage(pressure.phase)
        if pressure.halt is not None:
            self._fail(pressure.reason)
        elif pressure.phase == "finished":
            fresh_wall = (pressure.wall_touch is not None and pressure.wall is not None
                          and pressure.wall_touch >= pressure.wall)
            unloaded = (fresh_wall and pressure.clear is not None
                        and .060 < point[2] - pressure.bottom < .15
                        and self.gate.retained() and fresh)
            self.settled = self.settled + 1 if unloaded else 0
            self._stage("withdrawn")
            if not fresh_wall:
                self._fail("unconfirmed near-wall contact")
            elif self.settled >= 6:
                if self.order:
                    factory = getattr(self,"side_factory",_Sides)
                    self.sides = factory(pressure, self.gate, tips, root, frame, self.order)
                    self._stage("sides_clear_x")
                else:
                    self.done = True
                    self._stage("finished")
        return hold

    @torch.inference_mode()
    def predict(self, obs):
        self.diag = 4 * len(self.cmd)
        if not self.gate.samples or self.gate.samples[-1]["tick"] != self.diag:
            self.gate.observe(self.diag, obs)
        sample = self.gate.samples[-1]
        prev = self.cmd[-1][-1]
        if prev[15] >= 0:
            raise ValueError("expected a closed right-hand command at handoff")
        action = self._command(obs, prev, sample)
        if action.shape != (20,) or not np.isfinite(action).all() or action[15] >= 0:
            raise ValueError("invalid wipe command")
        chunk = np.repeat(action[None], 4, axis=0).astype(np.float32, copy=False)
        self.history.append((float(obs["gripper_pos"][1]), float(obs["eef_pos"][1, 2])))
        self.cmd.append(chunk.copy())
        self.grasp_age += 4
        return chunk

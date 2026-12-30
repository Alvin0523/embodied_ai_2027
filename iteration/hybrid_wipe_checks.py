"""CPU checks against public observations. No simulator is started by this file."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch

from hybrid_wipe import LiveWipe, _measured, make_anchor, remember
from frontier_wipe import GripGate
from ground_data import CAMS


class CPUFeatures:
    """Exercise the actual two learned W12 heads without loading a VLM on CPU."""
    def build(self, images, q):
        assert tuple(images) == tuple(CAMS) and q.shape == (1, 77)
        return {"vl": torch.zeros(1, 192, 2048), "image": torch.ones(1, 192, dtype=torch.bool)}


class Evidence:
    def __init__(self, path):
        self.robot = dict(np.load(path / "robot.npz"))
        self.command = np.load(path / "trace.npz")["cmd"]
        contact = path / "wrist-evidence.json"
        if contact.exists():
            self.wrist = json.loads(contact.read_text())
        else:
            self.wrist = json.loads((path / "handoff.json").read_text())["gate"]
        self.close = self.wrist[0]["tick"]
        self.old = int(np.argmax(self.command[:, 15] < 0))
        self.release = self.old + int(np.argmax(self.command[self.old:, 15] > 0))
        assert self.old < self.release < self.close

    def obs(self, tick):
        return {key: self.robot[k][tick // 4] for key, k in
                zip(("joint_pos", "eef_pos", "eef_quat", "gripper_pos"), "qprg", strict=True)}

    def anchor(self):
        anchor = make_anchor()
        remember(anchor, self.obs(self.old))
        for tick in (self.old, self.release, self.close):
            anchor.observe(self.obs(tick), self.command[tick:tick+4])
        assert anchor.grips == 2
        return anchor

    def begin(self, tick, offset=0, order=()):
        # Only the last accepted command is supplied. The earlier history
        # slots are sentinels to detect any accidental command lookup.
        n = (tick + offset) // 4
        commands = [None] * (n - 1) + [self.command[tick-4:tick].copy()]
        history = [None] * n
        gate = GripGate(self.close + offset)
        return LiveWipe(CPUFeatures(), self.anchor(), self.close + offset,
                        commands, history, gate=gate, order=order)

    def sample(self, policy, tick, offset=0, fail=False):
        index = (tick - self.close) // 4
        policy.gate.samples = [dict(sample, tick=sample["tick"] + offset)
                               for sample in self.wrist[index-5:index+1]]
        if fail:
            policy.gate.samples[-1]["state"] = "lost"
        obs = self.obs(tick)
        obs.update({k: np.zeros((224, 224, 3), dtype=np.uint8) for k in CAMS})
        before = len(policy.cmd)
        command = policy.predict(obs)
        assert len(policy.history) == len(policy.cmd) == before + 1
        assert command.dtype == np.float32 and command.shape == (4, 20)
        assert (command[:, 15] < 0).all() and np.isfinite(command).all()
        assert np.array_equal(policy.cmd[-1], command)
        return command


def contact(path):
    evidence = Evidence(path)
    anchor = evidence.anchor()
    goal = np.array(anchor.first[:2], copy=True)
    goal[1] = max(goal[1], anchor.interior[1] - .09)
    def ready(t):
        tip, _, root, _ = _measured(evidence.obs(t))
        return np.linalg.norm(tip[1, :2] - goal) < .03 and .30 < tip[1, 2] - root[2] - anchor.low < .55
    start = next(t for t in range(evidence.close + 124, len(evidence.command), 4) if ready(t))
    a, b = evidence.begin(start), evidence.begin(start, 400)
    largest = 0.
    for tick in range(start, len(evidence.command), 4):
        out = evidence.sample(a, tick)
        # Changing diagnostic tick numbers alone must leave the output identical.
        assert np.array_equal(out, evidence.sample(b, tick, 400))
        largest = max(largest, float(np.max(np.abs(out - evidence.command[tick:tick+4]))))
        assert a.failed is None, (tick, a.reason)
        if a.done:
            break
    assert a.done and b.done and largest < 1.e-5
    print("Public contact comparison", start, tick, "largest absolute difference", largest)
    probe = evidence.begin(start)
    evidence.sample(probe, start)
    before = probe.cmd[-1][-1].copy()
    before[16:] = 0.
    blocked = evidence.sample(probe, start + 4, fail=True)
    assert np.array_equal(blocked, np.broadcast_to(before, (4, 20)))
    assert probe.failed is not None and not probe.done


def ingress(path):
    evidence = Evidence(path)
    anchor = evidence.anchor()
    def aligned(t):
        p, _, _, _ = _measured(evidence.obs(t))
        return np.linalg.norm(anchor.first[:2] - p[1, :2]) <= .120
    entry = next(t for t in range(evidence.close + 124, len(evidence.command), 4) if aligned(t))
    for tick in (evidence.close + 124, entry):
        first = evidence.begin(tick)
        second = evidence.begin(tick, 400)
        out = evidence.sample(first, tick)
        assert np.array_equal(out, evidence.sample(second, tick, 400))
        assert first.armed and not first.done and first.failed is None
        print("CPU head interface", tick, first.phase, "measured inset", first.inset_delta)
        if tick == entry and first.inset_delta > .012:
            assert first.phase == "align" and not out[:, 16:].any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact", type=Path)
    parser.add_argument("--ingress", type=Path)
    args = parser.parse_args()
    if args.contact:
        contact(args.contact)
    if args.ingress:
        ingress(args.ingress)

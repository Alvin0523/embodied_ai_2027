"""CPU checks for hybrid_after, using only recorded public sensors or explicit fakes.

Run from the project root with the train interpreter. No simulator, task score,
action playback into a simulator or GPU is involved. The ideal position plant
exercises decision logic, not contact physics.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
from scipy.spatial.transform import Rotation

import hybrid_after as aft
from frontier_replace import FORM, HEAD, yawrot
from intent_replace_cache import CAM
from tray_geometry import transform, arms


def frames(folder, start, end):
    with av.open(str(next(folder.rglob(HEAD + ".mp4")))) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(int(start / 50 / stream.time_base), stream=stream, backward=True)
        for f in video.decode(video=0):
            tick = round(f.pts * stream.time_base * 50)
            if tick > end:
                break
            if tick >= start and tick % 4 == 0:
                yield tick, f.to_ndarray(format="rgb24")


def read(folder, first, release, close):
    root = Path("out/recheck/hybrid") / folder / "0"
    robot = dict(np.load(root / "robot.npz"))
    command = np.load(root / "trace.npz")["cmd"]
    def obs(t):
        return {k: robot[v][t // 4] for k, v in
                zip(("joint_pos", "eef_pos", "eef_quat", "gripper_pos"), "qprg")}

    memory = aft.Memory()
    anchor = SimpleNamespace(interior=aft._measured(obs(first))[0][1], rate=.007892489433288574)
    memory.observe(obs(first), command[first:first+4])
    samples = []
    for tick, rgb in frames(root, release, close):
        data = {**obs(tick), HEAD: rgb}
        memory.observe(data, command[tick:tick+4])
        if memory.lock.goal is None and len(memory.lock.frames):
            samples.append(data)
        elif memory.lock.goal is not None:
            samples.append(data)
            if len(samples) > 7:
                break
        else:
            samples = []
    memory.observe(obs(close), command[close:close+4])
    assert memory.safe(memory.pad, anchor.interior)
    assert not memory.safe(memory.packed, anchor.interior)
    assert not memory.safe(memory.lock.goal, anchor.interior)
    assert not memory.safe(anchor.interior, anchor.interior)
    assert len(samples) >= 5
    lock = aft._Lock()
    for _ in range(10):
        data = samples[0]
        _, _, pos, base = aft._measured(data)
        lock.observe(data, pos, base)
    assert lock.goal is None
    lock = aft._Lock()
    for data in samples:
        _, _, pos, base = aft._measured(data)
        lock.observe(data, pos, base, memory.lock)
    assert lock.goal is not None
    print(folder, "camera/clearance", memory.clearance(memory.pad, anchor.interior))
    return memory, anchor, command[-1].copy(), obs(len(command) - 4)


class Gate:
    """Explicit idealized sponge retention until the commanded opening."""
    def __init__(self, z):
        self.samples = [dict(tick=-1, state="held", fresh=True, aligned=True, angle=1.15, height=z)]
        self.good = True

    def retained(self):
        return self.good

    def observe(self, tick, obs):
        self.samples.append(dict(tick=tick, state="held" if self.good else "lost",
                                 fresh=True, aligned=True, angle=1.15, height=obs["eef_pos"][1, 2]))


def make(fixture, offset=0):
    memory, anchor, row, _ = fixture
    prev = np.repeat(row[None], 4, 0)
    cmd = [prev.copy() for _ in range(1 + offset)]
    history = [(0., 0.) for _ in cmd]
    policy = aft.LiveAfter(memory, anchor, cmd, history, gate=Gate(memory.wrist_z))
    assert policy.failed is None, policy.failure
    return policy


def plant(fixture, offset=0):
    policy = make(fixture, offset)
    memory, anchor, row, data = fixture
    tips, _, root, base = aft._measured(data)
    row = row.copy()
    row[16:] = 0.
    # The sampled runs did not complete the wall set. Start with an explicitly
    # synthetic, raised wrist and let the feedback only see an ideal sensor.
    # Use the wall controller's measured-anchor clearance window. These
    # sensor fixtures stress the boundary and deliberately omit any physics.
    left = base.T @ (tips[0] - root)
    raised = anchor.interior + np.array([.155, -.18, .225])
    row[7:10] = base.T @ (raised - root) + .21 * aft._rotation(row[10:14])[:, 0]
    policy.cmd[-1][:] = row
    commands = []
    for _ in range(350):
        tips[0] = root + base @ left
        local = row[7:10]
        axis = base @ aft._rotation(row[10:14])
        ee = root + base @ local
        tip = ee - .21 * axis[:, 0]
        obs = {"eef_quat": np.stack([np.array([0., 0., 0., 1.]),
                                     Rotation.from_matrix(axis * [1., -1., -1.]).as_quat()]),
               "eef_pos": np.stack([tips[0], ee]),
               "gripper_pos": np.r_[0., 1.15 if row[15] < 0 else .1]}
        measured = (np.stack([tips[0], tip]), local, root.copy(), base)
        with patch.object(aft, "_measured", return_value=measured):
            chunk = policy.predict(obs)
        assert policy.failed is None, (policy.reason, policy.events)
        assert chunk.shape == (4, 20) and chunk.dtype == np.float32
        assert np.all(chunk == chunk[0]) and len(policy.cmd) == len(policy.history)
        row = chunk[-1].copy()
        commands.append(row)
        if policy.release is None:
            assert row[15] < 0
        else:
            assert row[15] > 0 and np.all(row[16:] == 0.)
        if policy.phase == "relocate":
            break
        vx, vy = (row[16]+row[17]) / 2., (row[17]-row[16]) / 2.
        root += base @ np.r_[vx, vy, 0.] * .08
    assert policy.phase == "relocate", (policy.phase, policy.events, policy.log[-1])
    event = next(e for e in policy.events if e["phase"] == "opening")
    assert np.linalg.norm(np.array(event["tip"]) - policy.drop) < .025
    assert policy.gate.samples[-1]["tick"] == policy.release
    print("ideal plant", len(commands), "decision chunks, open at", event["tip"])
    return np.array(commands)

def public(q, grip, gray, root, base):
    wrists = np.stack([transform(q, chain) for chain in arms])
    pos = wrists[:, :3, 3] @ base.T + root
    rotation = (base @ wrists[:, :3, :3]) * [1., -1., -1.]
    return dict(joint_pos=q, eef_pos=pos, eef_quat=Rotation.from_matrix(rotation).as_quat(),
                gripper_pos=grip, right_hand_camera_rgb=np.repeat(gray[..., None], 3, 2))


def contact(fixture, index, stale=False):
    """Reconstitute the recorded docked sensor frame for the trained voting head."""
    p = make(fixture)
    sample = dict(np.load(Path("out/recheck/intent-contact/93398") / str(index) / "request.npz"))
    p.release = 0
    p._stage("acquire")
    # Infer the local table orientation from the first previous wrist target.
    # This check never accesses a simulator. The unknown absolute world frame
    # is selected arbitrarily and consistently transformed with the sensors.
    base = yawrot(.72)
    yaw = aft._rotation(sample["previous"][0, 10:14]) @ FORM.T
    world_goal = p.mem.lock.goal
    p.contact.goal = world_goal.copy()
    p.contact.axis = base @ yaw[:, 0]
    p.contact.dock.parked = True
    p.cmd[-1][:] = sample["previous"][0]
    for i in range(3):
        gray = sample["wrist_gray"][0 if stale else i]
        root = world_goal - base @ sample["tray"][i]
        obs = public(sample["joints"][i], sample["grip"][i], gray, root, base)
        row = p.predict(obs)[0]
        assert p.failed is None, (p.reason, p.contact.log[-1:])
        expected = sample["issued"] if i == 2 and not stale else sample["unforced"][i]
        # Infer the angle only once, no future commands enter the controller.
        assert np.max(np.abs(row - expected)) < .0001, (row, expected, p.contact.log[-1])
    if stale:
        assert p.close is None and not p.done
        return
    assert p.close == 12 and not p.done
    assert [v["visual_class"] for v in p.visual] == ["replacement"] * 3
    print("contact", index, "votes", [v["intent_votes"] for v in p.contact.log],
          "max delta", np.max(np.abs(row - sample["issued"])))
    # Test the actual transition count with a synthetic raised reading.
    q = sample["joints"][-1].copy()
    from scipy.optimize import least_squares
    active = sorted({i for i, *_ in arms[1]} - {i for i, *_ in arms[0]})
    wrist = transform(q, arms[1])
    def residual(delta):
        trial = q.copy().astype(float)
        trial[active] += delta
        target = wrist.copy()
        target[2, 3] += .096
        return (transform(trial, arms[1]) - target)[:3].ravel()
    sol = least_squares(residual, np.zeros(len(active)))
    assert np.linalg.norm(sol.fun) < .001
    q[active] += sol.x
    high = public(q, np.array([0., 1.57]), gray, root, base)
    for i in range(6):
        cmd = p.predict(high)
        assert np.all(cmd[:, 15] < 0) and np.all(cmd[:, 16:] == 0.)
        assert p.done == (i == 5), (p.held, p.contact.raised, p.failure)
    assert p.pickup["held"] == 6 and p.pickup["peak"] - p.pickup["start"][2] >= .08


def main():
    for j, args in enumerate([("regturn-0/97351", 680, 1004, 1264), ("restore-a/97059", 976, 1296, 1708)]):
        f = read(*args)
        trial = make(f)
        trial.gate.good = False
        row = trial.predict(f[-1])[0]
        assert trial.failed is not None and row[15] < 0 and not row[16:].any()
        assert np.array_equal(plant(f), plant(f, 123))
        contact(f, j, stale=True)
        contact(f, j)
    print("PASS CPU sensor and decision checks only")


if __name__ == "__main__":
    main()

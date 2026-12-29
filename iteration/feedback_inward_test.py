"""Regression for a projected wrist branch during loaded sponge transport.

Reconstruct the public target and grip history from one stopped trace.
No simulation labels or fixture data are used to select actions.
"""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_transport_hook import (Gate, Lookahead, Target, WristCommand,
                                     TransportHook, propose, GOAL_Y, INWARD_X)

def check():
    root = Path(__file__).resolve().parents[1]
    path = root / "out/recheck/hybrid/whole-sensing/102510/14"
    handoff = json.loads((path / "handoff.json").read_text())
    rows = handoff["wipe"]
    hist = {r["tick"]: r for r in handoff["gate"]}
    model = Lookahead.from_project(root)
    with np.load(path / "robot.npz") as data:
        q, p, r, g = [data[k] for k in "qprg"]
    with np.load(path / "trace.npz") as data:
        cmd = data["cmd"]
    def obs(i):
        return dict(joint_pos=q[i], eef_pos=p[i], eef_quat=r[i], gripper_pos=g[i])
    start = rows[0][0] // 4
    u = Rotation.from_quat(r[start:start+5, 1]).as_matrix()
    xy = p[start:start+5, 1, :2] - .21*u[:, :2, 0]
    rhs = np.linalg.norm(xy, axis=1)**2 - np.square([row[2] for row in rows[:5]])
    goal = np.linalg.lstsq(2*(xy[1:]-xy[0]), rhs[1:]-rhs[0], rcond=None)[0]
    first = model.observe(obs(start))
    base = model.workspace.copy()
    anchor = SimpleNamespace(z={"low": base}, start_load=first.load,
                             high=max(1.3897413389454902, first.tip[2]))
    for tick in (1676, 1680):
        i = tick // 4
        n = i - start
        st = model.observe(obs(i))
        gap = np.linalg.norm(st.tip[:2]-goal)
        assert abs(gap - rows[n][2]) < 1.e-5
        act = WristCommand.from_accepted(cmd[tick-1])
        t = Target("transport", goal, anchor.high, base[1], (rows[n-4][2]-gap)/4)
        gate = Gate(True, True, True, first.load)
        assert propose(model, st, act, t, gate) is None
        for blocked in (replace(gate, retained=False), replace(gate, fresh=False),
                        replace(gate, aligned=False), replace(gate, descent_authorized=True)):
            assert propose(model, st, act, t, blocked, inward=True) is None
        hit = propose(model, st, act, t, gate, inward=True)
        assert hit and hit.dx == INWARD_X and hit.corrected_q60 >= .03
        assert -.255 == hit.goal_y == GOAL_Y
        calls = []
        def capture(*args):
            calls.append(anchor.z["low"].copy())
            return 1
        grip = SimpleNamespace(retained=lambda: True, samples=[hist[s] for s in range(tick-20, tick+1, 4)])
        w = SimpleNamespace(phase="transport", diag=tick, _command=capture, armed=True,
                            align=None, sides=None, pressure=None, done=False, failed=None,
                            log=rows[:n], anchor=anchor, gate=grip, goal=goal)
        hook = TransportHook(w, model)
        args = obs(i), cmd[tick-1], hist[tick]
        assert hook.command(*args) == 1 and hook.plan is None
        assert np.array_equal(calls[-1], base)
        hook.allow_inward = True
        assert hook.command(*args) == 1 and hook.plan == hit
        assert np.isclose(calls[-1][0], base[0]+INWARD_X)
        assert -.255 <= calls[-1][1] < base[1]
        assert anchor.z["low"] is base and np.array_equal(base, model.workspace)
        changed = base + [.001, 0.]
        anchor.z["low"] = changed
        try:
            assert hook.command(*args) == 1 and hook.closed
            assert np.array_equal(calls[-1], changed)
            assert hook.events[-1]["event"] == "anchor changed"
            cold = TransportHook(w, model)
            cold.allow_inward = True
            assert cold.command(*args) == 1 and cold.plan is None
        finally:
            anchor.z["low"] = base
        print(tick, "guarded inward transport", hit)

if __name__ == "__main__":
    check()

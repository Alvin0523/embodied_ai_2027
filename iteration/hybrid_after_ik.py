"""CPU-only local reachability check. It never issues commands or loads task state.

Examine a saved public sensor trace at a measured wrist stall. The frame is
the robot base at that instant. Positive x goes forward, positive y left.
This is a local fixed-torso approximation without contacts or collision tests.
The result can change with joint regularization or the starting arm posture.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tray_geometry import arms, default, transform

# Same right-arm order and limit data as seat_relook.py
INDEX = np.array([x[0] for x in arms[1][-7:]])
LO, HI = np.radians([[-172.13, -92.13, -167.13, -107.13, -167.13, -42.13, -88.13],
                     [172.13, 92.13, 167.13, 147.13, 167.13, 47.13, 88.13]])
ZERO = np.array(default)[INDEX]


def finger(pose):
    return pose[:3, 3] - .21 * pose[:3, 0]


def solve(q, quat, *, dz=0., dxy=None, tip_goal=None, joint_limit=.25, margin=.010,
          max_iter=30, angle_scale=.12):
    """Set dxy=None to optimize planar translation, or pass a 2-vector to freeze it.

    q holds the public robot joint_pos. quat is the requested link orientation
    in base coordinates (xyzw). tip_goal, if supplied, is in the original base
    frame. The optional dz then moves the target vertically in that frame.
    """
    q = np.array(q, dtype=float, copy=True)
    start = q[INDEX] + ZERO
    pose = transform(q, arms[1])
    initial = finger(pose)
    goal = np.array(initial if tip_goal is None else tip_goal, dtype=float, copy=True)
    goal[2] += dz
    orientation = Rotation.from_quat(quat)
    free = dxy is None
    extra = np.array([.16, .16]) if free else np.zeros(0)
    low = np.r_[np.maximum(LO + margin, start - joint_limit), -extra]
    high = np.r_[np.minimum(HI - margin, start + joint_limit), extra]

    def unpack(u):
        trial = q.copy()
        trial[INDEX] = u[:7] - ZERO
        shift = u[7:] if free else np.asarray(dxy)
        return trial, shift

    def metric(u):
        trial, shift = unpack(u)
        w = transform(trial, arms[1])
        error = finger(w) - goal
        error[:2] += shift
        angle = (orientation.inv() * Rotation.from_matrix(w[:3, :3])).as_rotvec()
        return error, angle, u[:7] - start

    def residual(u):
        error, angle, reg = metric(u)
        return np.r_[error / .006, angle / angle_scale, reg * .1, u[7:] / .16]

    seed = np.clip(np.r_[start, np.zeros_like(extra)], low, high)
    z = least_squares(residual, seed, bounds=(low, high), max_nfev=max_iter,
                      ftol=1.e-6, xtol=1.e-6)
    trial, shift = unpack(z.x)
    error, angle, delta = metric(z.x)
    return dict(q=trial, shift=shift, tip=initial, error=error, angular=angle,
                delta=delta, joints=z.x[:7], success=z.success, nfev=z.nfev)


def main(folder, tick):
    diagnostic = (folder / "diagnostic_robot.npz").exists()
    sensor = "diagnostic_robot.npz" if diagnostic else "robot.npz"
    trace = "diagnostic_commands.npz" if diagnostic else "trace.npz"
    values = np.load(folder / sensor)["q"]
    actions = np.load(folder / trace)["cmd"]
    assert 0 < tick < len(actions) and tick % 4 == 0 and tick // 4 < len(values)
    q, quat = values[tick // 4], actions[tick - 1, 10:14]
    print("start joints deg", np.degrees(q[INDEX] + ZERO).round(2))
    print("measured tip", finger(transform(q, arms[1])).round(4))
    for limit in (.25, np.inf):
        for dz in (0., -.06, -.12, -.20):
            for shift in ((0., 0.), None):
                r = solve(q, quat, dz=dz, dxy=shift, joint_limit=limit)
                print("joint bound", limit, "dz", dz, "base shift", r["shift"].round(4),
                      "tip mm", round(np.linalg.norm(r["error"]) * 1000, 2),
                      "rotation rad", round(np.linalg.norm(r["angular"]), 4),
                      "dq norm", round(np.linalg.norm(r["delta"]), 3), "converged", r["success"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("tick", type=int)
    args = p.parse_args()
    main(args.folder, args.tick)

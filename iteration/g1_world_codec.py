"""Reversible GalBot world-coordinate interface, independent of task or controller.

observe(q, p, r) consumes public, simultaneous joint_pos, eef_pos and eef_quat.
B maps the robot root to the environment-local world. Use B at each action's
execution tick. Never cache an already converted root chunk while the base moves.
All controls remain direct learned outputs. Only wrist coordinates are changed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
try:
    from . import g1d6_codec as d6
except ImportError:
    import g1d6_codec as d6


def _chains():
    raw = Path(__file__).with_name("kinematics.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "953ab9dfae34fec2d5aeb0c45c12f68be03534d5dec1c8ae5fc4bb181ff84c9c":
        raise ValueError("Unknown GalBot joint definitions")
    defaults, chains = json.loads(raw)
    specs = []
    for chain in chains:
        if any(axis != [0, 0, 1] for i, a, axis, b in chain):
            raise ValueError("Unexpected joint axis")
        pre = np.eye(4)
        terms = []
        for i, a, _, b in chain:
            terms.append((i, pre @ np.array(a)))
            pre = np.array(b)
        specs.append((terms, pre))
    return np.array(defaults), specs


_DEFAULTS, _SPECS = _chains()
STATE_FIELDS = ([f"joint_pos.{j}" for j in range(77)] +
                ["world." + k for k in d6.FIELDS[:18]] +
                ["base.x", "base.y", "base.cos_yaw", "base.sin_yaw"])
ACTION_FIELDS = ["world." + k for k in d6.FIELDS[:18]] + d6.FIELDS[18:]


def _fk(q):
    """Exact robot kinematics from recorded URDF/USD joint transforms."""
    v = q + _DEFAULTS
    c, s = np.cos(v), np.sin(v)
    arms = []
    for terms, post in _SPECS:
        t = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
        for i, pre in terms:
            t = t @ pre
            u, w = c[..., i, None], s[..., i, None]
            x, y = t[..., :, 0], t[..., :, 1]
            t[..., :, 0], t[..., :, 1] = u*x + w*y, u*y - w*x
        arms.append(t @ post)
    return np.stack(arms, -3)


def _matrix(quat):
    x, y, z, w = np.moveaxis(d6._unit(quat), -1, 0)
    m = np.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)
    ), -1)
    return m.reshape(quat.shape[:-1] + (3,3))


def observe(q, eef_pos, eef_quat, *, return_sides=False):
    """Return 99 public state channels and the simultaneous root pose B [4,4].

    Supports arbitrary leading dimensions. Neither demonstrations nor a robot
    location prior are needed. The local X half-turn corrects the active
    simulator's FrameTransformer sensor. It must never be applied to actions.
    """
    q, _ = d6._check(q, 77)
    shape = q.shape[:-1]
    p, _ = d6._check(eef_pos, 3)
    r, _ = d6._check(eef_quat, 4)
    if p.shape != shape+(2,3) or r.shape != shape+(2,4):
        raise ValueError("Expected synchronous left and right wrist sensors")
    world = _matrix(r) * np.array([1., -1., -1.])
    fk = _fk(q)
    rot = world @ fk[..., :3, :3].swapaxes(-1,-2)
    pos = p - (rot @ fk[..., :3,3:4])[...,0]
    # Orthogonalize the averaged bilateral estimate. Both arms estimate the
    # same transform, up to the sensor precision and numerical FK precision.
    avg = rot.mean(axis=-3)
    x = d6._unit(avg[..., :,0])
    z = d6._unit(np.cross(x, avg[..., :,1]))
    y = np.cross(z, x)
    b = np.zeros(shape+(4,4))
    b[..., :3,:3] = np.stack((x,y,z),-1)
    b[..., :3,3] = pos.mean(axis=-2)
    b[..., 3,3] = 1.
    hands = np.concatenate((p, world[..., :,0], world[..., :,1]), -1)
    state = np.concatenate((q, hands.reshape(shape+(18,)), b[..., :2,3], d6._unit(x[..., :2])), -1)
    out = state.astype(np.float32), b
    return out + (pos, rot) if return_sides else out


def _change(controls, base, inverse):
    a, dtype = d6._check(controls, 24)
    shape = a.shape[:-1]
    b = np.asarray(base, dtype=np.float64)
    if b.shape != shape+(4,4) or not np.isfinite(b).all():
        raise ValueError("Supply one observed root transform per executed command")
    rot = b[..., :3,:3]
    origin = b[..., None,:3,3]
    # Row-vector layout in memory, one vector each for XYZ and the 2 columns.
    wrists = a[..., :18].reshape(shape+(2,3,3)).copy()
    if inverse:
        wrists[..., :,0,:] -= origin
    flat = wrists.reshape(shape+(6,3)) @ (rot if inverse else rot.swapaxes(-2,-1))
    if not inverse:
        flat[..., ::3,:] += origin
    return np.concatenate((flat.reshape(shape+(18,)), a[...,18:]), -1).astype(dtype, copy=False)


def encode(local20, base):
    """Local root actions to public world targets at each paired source row."""
    a, dtype = d6._check(local20, 20)
    return _change(d6.encode(a), base, False).astype(dtype, copy=False)


def decode(world24, base):
    """Unnormalized GR00T output to root commands, given current public base."""
    a, dtype = d6._check(world24, 24)
    return d6.decode(_change(a, base, True)).astype(dtype, copy=False)

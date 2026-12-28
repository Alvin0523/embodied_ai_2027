"""Offline counterfactual free-drive motion, never a policy or inference module.

The endpoint is the measured demonstration pose. We solve for a small change
of the original joystick trace with terminal velocity AND pose constraints.
Every accepted path is screened for clearance at the measured and commanded
finger poses. This is a geometric admission test, not a dynamics rollout.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import lfilter
from generalist_codec_open import GEO, zrotation

HZ = 50.
ALPHA = .1
LIMIT = np.array([1., .7, 1.])
MAX_TICKS = 120
MIN_TICKS = 60
GAP = .008
ASSET = Path("ecm2027_sim_track/robofinals/data/assets")
WHEEL = np.array([[1., 1., 1., 1.], [-1., 1., 1., -1.],
                  [-1., 1., -1., 1.], [1., 1., -1., -1.]])


def xy(a):
    return a[..., 0] + 1j*a[..., 1]


def cols(z):
    return np.stack((z.real, z.imag), -1)


def zmat(yaw):
    return Rotation.from_euler("z", np.asarray(yaw).reshape(-1, 1)).as_matrix()


def measure_bounds():
    """Enclose all 239 task colliders and all 52 robot colliders on CPU."""
    from pxr import Usd, UsdGeom, UsdPhysics
    def transform(p):
        return np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    scene = Usd.Stage.Open(str(ASSET/"Scene/scene04_1.usd"))
    groups = {}
    count = 0
    for prim in scene.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        name = str(prim.GetPath()).split("/")[2]
        if name == "FlatGrid":
            continue  # wheel/ground contact is part of the mechanism
        assert prim.IsA(UsdGeom.Mesh)
        T = transform(prim)
        v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ T[:3, :3].T + T[:3, 3]
        if name == "Table291":
            if v[:, 2].min() < .3:
                name = "leg-left" if v[:, 0].mean() < 0 else "leg-right"
        groups.setdefault(name, []).append(v)
        count += 1
    assert count == 239 and len(groups) == 8
    # Over-enclose each fixture group. The hinge stays closed throughout the
    # screened prefix. Box and workpiece envelopes include extra displacement.
    boxes = {}
    for name, points in groups.items():
        v = np.concatenate(points)
        pad = .005 if name in ("Table291", "leg-left", "leg-right", "Chamber001_01") else .035
        boxes[name] = np.stack((v.min(0)-pad, v.max(0)+pad))
    # Entire sponge reset range, every yaw, extra 2 cm along all axes.
    # Covers the resting height as well as the initial airborne tool.
    boxes["sponge"] = np.array([[.24, -.63, .70], [.50, -.37, .935]])
    stage = Usd.Stage.Open(str(ASSET/"galbot_one_golf_description/usd/galbot_one_golf.usda"))
    base_link = transform(stage.GetPrimAtPath("/galbot_one_golf/base_link"))[:3, 3]
    wheels = []
    meshes = []
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        link = str(p.GetPath()).split("/")[2]
        if p.IsA(UsdGeom.Sphere):
            m = transform(p)
            parent = transform(stage.GetPrimAtPath("/galbot_one_golf/"+link))[:3, 3]
            center = transform(stage.GetPrimAtPath("/galbot_one_golf/"+link[:7]))[:3, 3]
            r = float(p.GetAttribute("radius").Get())*np.linalg.norm(m[:3, 0])
            wheels.append(np.linalg.norm(center-base_link)+np.linalg.norm(parent-center)
                          +np.linalg.norm(m[:3, 3]-parent)+r)
        else:
            assert p.IsA(UsdGeom.Mesh) and link.endswith("finger_link")
            meshes.append(link)
    assert len(wheels) == 40 and max(wheels) < .37 and len(meshes) == 12, (len(wheels), max(wheels), len(meshes))
    for hand in ("left", "right"):
        for side in ("l", "r"):
            part = hand + "_gripper_" + side
            assert meshes.count(part+"_finger_link") == len(GEO[part]["pieces"]) == 3
    return dict(boxes=boxes, wheels=np.array([boxes["leg-left"], boxes["leg-right"]]),
                wheel_radius=.37, wheel_bound=max(wheels), meshes=count)


def fingers(q, w, R):
    """Enclose all three USD collision pieces of each of the four fingertips."""
    centers = []
    frames = []
    sizes = []
    for h, hand in enumerate(("left", "right")):
        for f, side in enumerate(("l", "r")):
            d = GEO[hand+"_gripper_"+side]
            H, G, A, B = np.asarray(d["transforms"])
            T = H @ zrotation(q[:, 65+h*4+(1, 3)[f]]) @ G @ A @ zrotation(q[:, 73+h*2+f]) @ B
            pieces = np.asarray(d["pieces"])
            lo, hi = pieces[:, 0].min(0), pieces[:, 1].max(0)
            relative = T[:, :3, :3] @ ((hi+lo)/2) + T[:, :3, 3]
            centers.append(w[:, h]+(R[:, h] @ relative[..., None])[..., 0])
            frames.append(R[:, h] @ T[:, :3, :3])
            sizes.append((hi-lo)/2)
    return np.stack(centers, 1), np.stack(frames, 1), np.stack(sizes)


def hand_tracks(raw, action, xyz, rot):
    """Both measured and commanded poses use the same open finger geometry."""
    n = len(xyz)
    q = raw["q"][:n]
    wrist = raw["wrist"][:n].astype("d")
    W = Rotation.from_quat(raw["orientation"][:n].reshape(-1, 4)).as_matrix().reshape(n, 2, 3, 3)
    measured = fingers(q, wrist, W*np.array([1., -1., -1.]))
    cmd = action[:n, :14].astype("d").reshape(n, 2, 7)
    goal = xyz[:, None]+np.einsum("nij,nhj->nhi", rot, cmd[..., :3])
    axes = Rotation.from_quat(cmd[..., 3:].reshape(-1, 4)).as_matrix().reshape(n, 2, 3, 3)
    target = fingers(q, goal, rot[:, None] @ axes)
    return tuple(np.concatenate((a, b), axis=1 if k < 2 else 0)
                 for k, (a, b) in enumerate(zip(measured, target)))


def _gaps(low, high, boxes):
    # Swept AABB over each adjacent sample pair, plus a fixed safety margin.
    lo = np.minimum(low[1:], low[:-1])
    hi = np.maximum(high[1:], high[:-1])
    gap = np.maximum(lo[..., None, :]-boxes[:, 1], boxes[:, 0]-hi[..., None, :])
    return gap.max(-1).min((1, 2))


def clearance(hand, base, newbase, turn, bounds):
    n = len(base)
    centers, frames, sizes = hand
    c = newbase[:, None] + np.einsum("nij,nhj->nhi", turn, centers[:n]-base[:, None])
    half = np.einsum("nhij,hj->nhi", abs(turn[:, None] @ frames[:n]), sizes)
    hgap = _gaps(c-half, c+half, np.stack(list(bounds["boxes"].values())))
    # The wheel assembly is enclosed by a radius-.37 sphere. Its upper
    # surface remains below the apparatus and tabletop. Only legs are low.
    assert (newbase[:, 2]+bounds["wheel_radius"]).max() < .60
    a, b = newbase[:-1, :2], newbase[1:, :2]
    low, high = np.minimum(a, b), np.maximum(a, b)
    legs = bounds["wheels"]
    delta = np.maximum(low[:, None]-legs[:, 1, :2], legs[:, 0, :2]-high[:, None])
    wgap = np.linalg.norm(delta.clip(min=0.), axis=-1).min(1)-bounds["wheel_radius"]
    return np.minimum(hgap, wgap)


def substeps(w):
    """Complex gain from body velocity to average over four 200 Hz substeps."""
    return np.exp(1j*w[:, None]*np.arange(4)/(4*HZ)).mean(1)


def solve(A, b, weight, low, high):
    """Weighted least change with linear constraints and per-axis box bounds."""
    d = np.zeros_like(weight)
    available = np.ones_like(weight, dtype=bool)
    for _ in range(20):
        W = weight * available
        normal = (A*W) @ A.T
        try:
            proposed = W*(A.T @ np.linalg.solve(normal, b-A@d))
        except np.linalg.LinAlgError:
            return None
        outside = ((proposed < low-1.e-10) | (proposed > high+1.e-10)) & available
        if not np.any(outside):
            result = d+proposed
            if np.isfinite(result).all() and abs(A@result-b).max() < 1.e-8:
                return result
            return None
        d[outside] = np.clip(proposed[outside], low[outside], high[outside])
        available[outside] = False
    return None


def counterfactual(pos, rot, command, shift):
    """Return a perturbation rejoining the original measured pose and velocity.

    The discrepancy between ideal and measured motion stays fixed in body
    coordinates. This retains slip without treating dead reckoning as truth.
    The 0.1 EMA is used only for feasible labels, never applied again to the
    already smoothed actions sent in the legacy format.
    """
    n = len(command)
    assert len(pos) == len(rot) == n+1 and command.shape == (n, 3)
    if np.all(np.asarray(shift) == 0.):
        return pos.copy(), np.zeros(n+1), command.copy()
    # Smooth yaw correction with exactly zero first and final changes.
    shape = np.sin(np.linspace(0., np.pi, n))**2
    dw = -shift[2]*HZ*shape/shape.sum()
    angle = np.r_[shift[2], shift[2]+np.cumsum(dw)/HZ]
    angle[-1] = 0.
    old = command.astype("d")
    beta = 1.-ALPHA
    unsmoothed = (old[1:]-beta*old[:-1])/ALPHA
    if (abs(unsmoothed) > LIMIT + 3.e-5).any():
        return None
    w = old[:, 2]+dw
    if np.max(abs((w[1:]-beta*w[:-1])/ALPHA)) > 1.+3.e-5:
        return None
    heading = np.arctan2(rot[:-1, 1, 0], rot[:-1, 0, 0])
    u = xy(old)
    offset = complex(shift[0], shift[1])
    measured = xy(pos)
    residual = np.diff(measured)*HZ*np.exp(-1j*heading)-substeps(old[:, 2])*u
    rotated = np.exp(1j*(heading+angle[:-1]))
    scale = rotated*substeps(w)
    natural = (rotated*residual+scale*u)/HZ
    missing = measured[-1]-measured[0]-offset-natural.sum()

    # Each unit change in the pre-filter joystick affects this tick and
    # its causal tail. Two position and two velocity constraints suffice.
    influence = lfilter([ALPHA], [1., -beta], scale[::-1])[::-1][1:]
    tail = ALPHA*beta**np.arange(n-2, -1, -1)
    z = np.zeros_like(tail)
    A = np.stack((np.r_[influence.real, -influence.imag],
                  np.r_[influence.imag, influence.real], np.r_[tail, z], np.r_[z, tail]))
    cap = LIMIT[:2]
    stick = unsmoothed[:, :2]
    # Preserve recorded input bounds and limit the change even on slow traces.
    low = np.maximum(-cap-stick, -.38*cap)
    high = np.minimum(cap-stick, .38*cap)
    weight = np.broadcast_to(shape[1:, None]+.035, stick.shape)*cap**2
    change = solve(A, np.array([missing.real*HZ, missing.imag*HZ, 0., 0.]),
                   weight.T.ravel(), low.T.ravel(), high.T.ravel())
    if change is None:
        return None
    change = change.reshape(2, -1).T
    extra = lfilter([ALPHA], [1., -beta], np.vstack((np.zeros((1, 2)), change)), axis=0)
    v = u+xy(extra)
    out = np.c_[cols(v), w]
    expected = (rotated*residual+scale*v)/HZ
    changed = measured[0]+offset+np.r_[0.j, np.cumsum(expected)]
    if abs(changed[-1]-measured[-1]) > 2.e-8 or abs(out[-1]-old[-1]).max() > 2.e-8:
        return None
    p = pos.copy()
    p[:, :2] = cols(changed)
    p[-1] = pos[-1]
    out[0], out[-1] = old[0], old[-1]
    if ((abs(out) > LIMIT+1.e-6).any()
            or (abs((out[1:]-beta*out[:-1])/ALPHA) > LIMIT+3.e-5).any()
            or np.linalg.norm(p[:, :2]-pos[:, :2], axis=1).max() > .19):
        return None
    return p, angle, out


def residual_check(p, rot, body):
    """Independent four-substep check in body axes including the yaw increment."""
    yaw = np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
    theta = yaw[:-1, None]+body[:, 2, None]*(np.arange(4)/200.)
    u, v = body[:, 0, None], body[:, 1, None]
    local = (np.diff(p[:, :2], axis=0)*HZ -
             np.stack(((np.cos(theta)*u-np.sin(theta)*v).mean(1),
                       (np.sin(theta)*u+np.cos(theta)*v).mean(1)), 1))
    co, si = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    return np.stack((co*local[:, 0]+si*local[:, 1], -si*local[:, 0]+co*local[:, 1],
                     HZ*np.diff(yaw)-body[:, 2]), axis=1)

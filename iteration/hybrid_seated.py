"""Causal visual cross-check of an installation after measured release and withdrawal.

Construct Seated(old, obs) at the original interior grip. Supply the measured old
right fingertip in world coordinates and the same public observation. Call
observe(obs) after the gripper has physically withdrawn from the replacement.
The result is visual corroboration only. It cannot establish contact or dwell.
"""
from collections import deque
import hashlib

import cv2
import numpy as np

from hybrid_wipe import _measured
from tray_geometry import camera, pixels


HEAD = "first_person_camera_rgb"
SCALE = .002
# Top-down metric patch near the original grip. A point on the visible disk
# is below the handle. The same nominal height is used before and after.
DEPTH = .065
_Y, _X = np.indices((260, 260))
_PATCH = np.stack((130 - _Y, 130 - _X, 0 * _X), axis=-1) * SCALE
_ANGLES = np.arange(64) * (2 * np.pi / 64)
_RAY = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1).astype("f")
_RADII = np.array([1., .64], dtype="f")[None, :, None, None]


def _candidates(xy, radius):
    return np.repeat(xy, len(radius), axis=0), np.tile(radius, len(xy))


def _sample(xy, radius):
    direction = _RADII * _RAY
    grid = xy[:, None, None, :] + radius[:, None, None, None] * direction
    pos = np.rint(grid).clip(0, 259).astype(np.int32)
    return pos[..., 1] * 260 + pos[..., 0]


_COARSE = _candidates(np.mgrid[80:181:4, 80:181:4].reshape(2, -1).T, np.arange(70, 81, 2))
_SCAN = _sample(*_COARSE)
_FINE = _candidates(np.mgrid[-5:6, -5:6].reshape(2, -1).T, np.arange(70, 81))


def _responses(fields, sample, radius):
    x, y, weight = fields
    dot = x[sample] * _RAY[:, 0] + y[sample] * _RAY[:, 1]
    response = (dot * dot) ** 2 * weight[sample]
    raw = response.mean(2)
    # Prefer evidence distributed around the circle over isolated highlights.
    # The soft radius prior is the approximate median across TRAIN views.
    saturated = np.minimum(response, .45).mean(2)
    score = (raw[:, 0] + .64 * raw[:, 1] + .65 * (saturated[:, 0] + .64 * saturated[:, 1])
             - .0052 * abs(radius - 74))
    return score, raw, response


def fit(rectified):
    """Fit the replacement's two concentric edges. The empty pedestal has no outer edge."""
    gray = cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY).astype("f")
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * .125
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * .125
    strength = cv2.magnitude(gx, gy)
    denom = np.maximum(strength, 1.)
    fields = [(v / denom).ravel() for v in (gx, gy)] + [(strength / (strength + 7.)).ravel()]
    xy, radius = _COARSE
    score = _responses(fields, _SCAN, radius)[0]
    first = xy[score.argmax()]
    competitor = float(score[np.linalg.norm(xy - first, axis=1) > 12].max())
    xy = _FINE[0] + first
    radius = _FINE[1]
    score, raw, response = _responses(fields, _sample(xy, radius), radius)
    j = int(score.argmax())
    outer, inner = map(float, raw[j])
    coverage = float(np.mean(response[j, 0] > .2))
    margin = float(score[j] - competitor)
    # No amount of support on the smaller central circle certifies an
    # installed part in the absence of a detectable external circumference.
    visible = (outer >= .25 and coverage >= .45 and outer + .64 * inner >= .35
               and margin >= .012 and np.all(np.abs(xy[j] - 130) <= 50))
    return dict(offset=(SCALE * (130 - xy[j, ::-1])).tolist(), radius=float(radius[j] * SCALE),
                outer=outer, inner=inner, coverage=coverage, margin=margin, visible=bool(visible))


def locate(rgb, joints, grip_local):
    """Register the head-camera image on a horizontal plane in the measured base."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        return None
    if not np.isfinite(grip_local).all() or not np.isfinite(joints).all():
        return None
    point = np.array(grip_local, copy=True, dtype=float)
    point[2] -= DEPTH
    cam = camera(joints)
    if (point - cam[:3, 3]) @ cam[:3, 2] < .30:
        return None
    uv = pixels(cam, point + _PATCH)
    if not np.isfinite(uv).all():
        return None
    rectified = cv2.remap(rgb, uv.astype("f"), None, cv2.INTER_LINEAR)
    result = fit(rectified)
    x, y = np.rint(130 - np.asarray(result["offset"])[::-1] / SCALE).astype(int)
    roi = uv[y, x]
    in_frame = bool(55. < roi[0] < 585. and 55. < roi[1] < 425.)
    result["visible"] &= in_frame
    return result


class Seated:
    """One episode and one observed original grip. Never trust stale image repeats."""
    def __init__(self, old, obs=None):
        self.old = np.asarray(old, dtype=float).copy()
        self.center = self.reference = None
        self.log = []
        self.window = deque(maxlen=5)
        self.hashes = deque(maxlen=5)
        self.verified = False
        self.release_estimate = None
        if obs is not None:
            self.capture(obs)

    def _register(self, obs, initial):
        image = obs.get(HEAD)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            return dict(visible=False, reason="missing head camera")
        key = hashlib.blake2s(np.ascontiguousarray(image), digest_size=12).digest()
        if key in self.hashes:
            return dict(visible=False, reason="stale head camera")
        self.hashes.append(key)
        try:
            tips, _, root, frame = _measured(obs)
        except (ValueError, KeyError):
            return dict(visible=False, reason="inconsistent public pose")
        grip = float(obs["gripper_pos"][1])
        if not np.isfinite(grip):
            return dict(visible=False, reason="invalid gripper reading")
        if not initial and (abs(grip) >= .45 or tips[1, 2] - self.old[2] < .08):
            return dict(visible=False, reason="need open gripper above seat")
        fit_info = locate(image, obs["joint_pos"], frame.T @ (self.old - root))
        if fit_info is None:
            return dict(visible=False, reason="invalid projection")
        delta = frame @ np.r_[fit_info["offset"], 0.]
        world = self.old.copy()
        world[:2] += delta[:2]
        fit_info["center"] = world.tolist()
        return fit_info

    def capture(self, obs):
        """Capture the old disk in the same frame as its observed grasp."""
        self.center = None
        self.hashes.clear()
        self.window.clear()
        self.verified = False
        self.release_estimate = None
        self.reference = self._register(obs, True)
        if self.reference["visible"]:
            self.center = np.array(self.reference["center"])
        return self.center

    def observe(self, obs):
        """Return a five-view consensus, after physical release and withdrawal only."""
        self.verified = False
        if self.center is None:
            self.log.append(dict(visible=False, reason="no old disk registration"))
            return False
        entry = self._register(obs, False)
        self.log.append(entry)
        if not entry["visible"]:
            self.window.clear()
            return False
        point = np.asarray(entry["center"])[:2]
        entry["shift"] = float(np.linalg.norm(point - self.center[:2]))
        self.window.append(point)
        if len(self.window) < self.window.maxlen:
            return False
        centers = np.stack(self.window)
        median = np.median(centers, 0)
        resid = np.linalg.norm(centers - median, axis=1)
        shift = np.linalg.norm(centers - self.center[:2], axis=1)
        # Keep margin inside the placement tolerance for projection uncertainty.
        # At least four readings must agree on a single location.
        entry["median_shift"] = float(np.linalg.norm(median - self.center[:2]))
        agreed = (resid < .016) & (shift < .035)
        self.verified = bool(entry["median_shift"] < .032 and agreed.sum() >= 4 and agreed[-1])
        if not self.verified and self.release_estimate is not None:
            result = corroborate(self.log,self.center,self.release_estimate)
            if result is not None:
                entry["corroboration"] = result
                self.verified = result["verified"]
        entry["verified"] = self.verified
        return self.verified

def corroborate(frames,origin,estimated):
    """Independent second check after the jaw is open and the hand is clear.

    A stable image can show a misplaced disk. A good held pose can be lost
    after opening. Require both to be consistent with the original location.
    """
    if len(frames)<16 or origin is None or estimated is None:return None
    items=list(frames)[-16:]
    if not all(e.get('visible') for e in items):return None
    center=np.asarray(origin)[:2]
    positions=np.array([e['center'][:2]for e in items])
    predicted=np.asarray(estimated)[:2]
    if not np.isfinite(np.r_[positions.reshape(-1),predicted,center]).all():return None
    med=np.median(positions,axis=0)
    scatter=float(np.percentile(np.linalg.norm(positions-med,axis=1),90))
    radial=np.linalg.norm(positions-center,axis=1)
    # Retain the original 32 mm condition for inferred placement at release.
    # The subsequent camera must show the stationary ring inside the task's
    # 50 mm tolerance even with measured scatter and two pixels of error.
    camera=float(np.linalg.norm(med-center))
    release=float(np.linalg.norm(predicted-center))
    drift=float(np.linalg.norm(med-predicted))
    upper=camera+scatter+2*SCALE
    margin=np.median([e['margin']for e in items])
    quality=np.median([e['coverage']for e in items])
    ok=bool(release<.032 and drift<.035 and upper<.050 and scatter<.008
            and np.max(radial)<.050 and margin>=.045 and quality>=.5)
    return dict(verified=ok,release=release,drift=drift,camera=camera,upper=upper,
                scatter=scatter,views=len(items),quality=float(quality),margin=float(margin))

"""Galbot command validation, wire representation and accepted feedback."""

import numpy as np

_ALPHA = float(np.float32(0.1))
_POS = (0, 1, 2, 7, 8, 9)
_QUATS = (slice(3, 7), slice(10, 14))


def _reject(mask, why):
    bad = np.flatnonzero(mask)
    if bad.size:
        raise ValueError(f"{why} in rows {bad.tolist()}")


def _matrix(value, width):
    rows = np.asarray(value, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != width or not len(rows):
        raise ValueError(f"expected a nonempty [N,{width}] array")
    _reject(~np.isfinite(rows).all(axis=1), "non-finite values")
    return rows


def _project(wheels):
    # Same operations and order as GalbotBaseVelocityAction.adapt_full_action.
    w1, w2, w3, w4 = wheels.T
    return np.stack(((w1 + w2 + w3 + w4) / 4,
                     (-w1 + w2 + w3 - w4) / 4,
                     (-w1 + w2 - w3 + w4) / 4), axis=1)


def accepted(wire):
    """Predict the server's 19D echo. Always use the actual echo for feedback."""
    rows = np.asarray(wire)
    if rows.ndim != 2 or rows.shape[1] not in (19, 20):
        raise ValueError("expected [N,19] or [N,20] commands")
    rows = _matrix(rows, rows.shape[1])
    _reject((np.abs(rows[:, _POS]) > 10).any(axis=1), "arm coordinate exceeds ±10")
    echo = rows[:, :19].copy()
    if rows.shape[1] == 20:
        wheels = rows[:, 16:]
        _reject((np.abs(wheels) > 30).any(axis=1), "legacy wheel exceeds ±30")
        # The gRPC guard uses float64. The action manager projects in float32.
        base = _project(wheels.astype(np.float64))
        echo[:, 16:] = _project(wheels)
    else:
        base = rows[:, 16:]
    _reject((np.abs(base) > 10).any(axis=1), "base component exceeds ±10")
    for part in _QUATS:
        norms = np.linalg.norm(rows[:, part].astype(np.float64), axis=1)
        _reject(norms < 1e-6, "arm quaternion norm below 1e-6")
        echo[:, part] = rows[:, part] / norms[:, None]
    return echo


def processed_base(previous, echo, *, wire_dim):
    """Advance once from a confirmed, non-reset server echo."""
    raw = _matrix(echo, 19)[:, 16:]
    if wire_dim == 20:
        return raw.copy()
    if wire_dim != 19:
        raise ValueError("wire_dim must be 19 or 20")
    prior = _matrix(previous, 3)
    if prior.shape != raw.shape:
        raise ValueError("expected one processed velocity per environment")
    # torch.lerp uses a float32 difference and a fused multiply-add.
    return (prior.astype(np.float64) + (raw - prior).astype(np.float64) * _ALPHA).astype(np.float32)


def encode(legacy, previous, *, wire_dim):
    """Transport a decoded legacy action. Preserve both arms and both grippers."""
    rows = _matrix(legacy, 20)
    echo = accepted(rows)
    if wire_dim == 20:
        return rows.copy()
    if wire_dim != 19:
        raise ValueError("wire_dim must be 19 or 20")
    prior = _matrix(previous, 3).astype(np.float64)
    if prior.shape[0] != len(rows):
        raise ValueError("expected one processed velocity per environment")
    # 19D uses native smoothing. Compute its inverse before float32 serialization.
    # Some desired transitions cannot be reached in one legal native command.
    native = rows[:, :19].copy()
    native[:, 16:] = prior + (echo[:, 16:].astype(np.float64) - prior) / _ALPHA
    _reject((np.abs(native[:, 16:]) > 10).any(axis=1), "inverse EMA exceeds ±10")
    return native

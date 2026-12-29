"""Numpy-only absolute 20-D GalBot commands <-> 24-D column representation.

Use decode() AFTER the GR00T processor unnormalizes the 24 real channels. Both
functions support arbitrary leading dimensions. No state, task, base projection,
motion constraint, phase decision or control logic is applied.
"""
import numpy as np

FIELDS = [
    f"{side}.{field}"
    for side in ("left", "right")
    for field in ("x","y","z","r00","r10","r20","r01","r11","r21")
] + ["left.grip","right.grip","wheel0","wheel1","wheel2","wheel3"]


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(length > 1e-10):
        raise ValueError("Degenerate rotation vector or quaternion")
    return x / length


def _check(x, d):
    a = np.asarray(x)
    if a.ndim < 1 or a.shape[-1] != d or not np.isfinite(a).all():
        raise ValueError(f"Expected finite [...,{d}] values")
    return a.astype(np.float64, copy=False), np.float64 if a.dtype == np.float64 else np.float32


def encode(action):
    a, dtype = _check(action, 20)
    pairs = a[..., :14].reshape(a.shape[:-1] + (2,7))
    x, y, z, w = np.moveaxis(_unit(pairs[...,3:]), -1, 0)
    columns = np.stack((
        1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w),
        2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w),
    ), axis=-1)
    wrists = np.concatenate((pairs[...,:3],columns), axis=-1).reshape(a.shape[:-1]+(18,))
    return np.concatenate((wrists,a[...,14:]), axis=-1).astype(dtype, copy=False)


def _xyzw(c0, c1):
    # Stably recover the largest-magnitude quaternion component first.
    c0 = _unit(c0)
    c1 = _unit(c1 - c0 * np.sum(c0*c1, axis=-1, keepdims=True))
    m00,m10,m20 = np.moveaxis(c0,-1,0)
    m01,m11,m21 = np.moveaxis(c1,-1,0)
    m02,m12,m22 = np.moveaxis(np.cross(c0,c1),-1,0)
    xx,yy,zz,ww = (1+m00-m11-m22, 1-m00+m11-m22, 1-m00-m11+m22, 1+m00+m11+m22)
    xy,xz,yz = m01+m10, m02+m20, m12+m21
    xw,yw,zw = m21-m12, m02-m20, m10-m01
    outer = np.stack((xx,xy,xz,xw, xy,yy,yz,yw, xz,yz,zz,zw, xw,yw,zw,ww),axis=-1)
    outer = outer.reshape(c0.shape[:-1]+(4,4))
    best = np.argmax(np.stack((xx,yy,zz,ww),axis=-1),axis=-1)
    q = _unit(np.take_along_axis(outer,best[...,None,None],axis=-2)[...,0,:])
    return np.where(q[...,3:4]<0,-q,q)


def decode(control):
    a, dtype = _check(control, 24)
    pairs = a[..., :18].reshape(a.shape[:-1]+(2,9))
    q = _xyzw(pairs[...,3:6],pairs[...,6:9])
    wrists = np.concatenate((pairs[...,:3],q),axis=-1).reshape(a.shape[:-1]+(14,))
    return np.concatenate((wrists,a[...,18:]),axis=-1).astype(dtype, copy=False)

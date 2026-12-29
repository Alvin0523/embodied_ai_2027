"""Detect lateral pad drift on the first wall, from six non-privileged signals.

The episode starts time zero at reset. Each tuple is (tick, x, y, jaw, fresh,
aligned, held), in the public frame. This module does not accept a task label.
"""
import numpy as np


def lateral_slip(rows, free_jaw):
    """One decision, 28 simulator ticks after entering the first dwell."""
    if len(rows)!=8:
        return False
    v=np.asarray(rows,dtype=np.float64)
    if v.shape!=(8,7) or not np.isfinite(v).all() or not np.isfinite(free_jaw):
        return False
    last=v[4:]
    change=np.abs(last[:,3]-free_jaw)
    return bool(np.all(np.diff(v[:,0])==4) and np.all(last[:,4:]==1)
                and np.all(np.diff(v[3:,2])<-.0005) and v[-1,2]-v[0,2]<-.002
                and np.all(np.abs(last[:,1]-v[0,1])<.001)
                and np.all((.001<change)&(change<.012)))


def observation(sample,point):
    return (int(sample['tick']),float(point[0]),float(point[1]),float(sample['angle']),
            bool(sample['fresh']),bool(sample['aligned']),sample['state']=='held')

"""Public policy packet schema, including measured world-axis tool readings."""
import numpy as np
from generalist_demo_late_wire import observation as common
def observation(d):
    tools={k:d[k] for k in ('eef_pos','eef_quat')}
    for k,shape in [('eef_pos',(2,3)),('eef_quat',(2,4))]:
        u=tools[k]
        assert u.shape==shape and u.dtype==np.float32 and np.isfinite(u).all()
    rest=common({k:v for k,v in d.items() if k not in tools})
    return {**rest,**tools}

"""Enforce a demonstrated working distance during raised diagonal pad transfer.

The GR00T-conditioned carry policy still produces arm and mobile base proposals.
Only restrict inward wrist drift above the chamber when a reach constraint is
active, releasing the restriction before the learned entry handoff.
"""
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np
import json
from hybrid_wipe import _fresh,_measured
from feedback_roll import LiveWipe as Original

def project(previous,proposed,measured,lower,gap,high):
    blend=min(float(np.clip((gap-.145)/.10,0.,1.)),float(np.clip((high-1.22)/.09,0.,1.)))
    if blend<=0 or proposed[0]>=lower:return None
    safe=min(lower,previous[0]+.003,measured[0]+.026)
    if safe<=proposed[0]:return None
    x=proposed.copy()
    x[0]+=blend*(safe-proposed[0])
    return x

class LiveWipe(Original):
    def __init__(self,*args,extent='reach',**kw):
        super().__init__(*args,tracking=True,**kw)
        assert extent in ('reach','reserve')
        f=json.loads(Path('out/recheck/field/pad-carry-reach-v1.json').read_text())
        assert f['kind']=='train' and f['episodes']>=600 and f['quantiles'][:2]==[10,20]
        self.min_range=f['forward'][int(extent=='reserve')]
        self.transfer_trace=[]
        self.diagonal=None
    def _command(self,obs,prev,sample):
        out=super()._command(obs,prev,sample)
        if (self.failed is not None or self.done or self.align is not None or
                self.pressure is not None or self.transport is None or self.turning
                or not self.gate.retained() or not _fresh(sample)):return out
        tips,local,root,frame=_measured(obs)
        if self.diagonal is None:
            axis=Rotation.from_quat(prev[10:14]).as_matrix()[:,0]
            self.diagonal=bool(axis[0]<-.5 and axis[1]<-.24)
        if not self.diagonal:return out
        point=tips[1]
        gap=float(np.linalg.norm(self.goal-point[:2]))
        x=project(prev[7:10],out[7:10],local,self.min_range,gap,point[2])
        if x is not None:
            self.transfer_trace.append(dict(tick=self.diag,observed=local.tolist(),desired=float(out[7]),
                           actual=float(x[0]),gap=gap,lag=float(np.linalg.norm(local-x))))
            out[7:10]=x
        return out

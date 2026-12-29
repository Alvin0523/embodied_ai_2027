"""Correct the stance before starting a loaded roll at a joint stop.

Use only the measured robot frame, verified held sponge, learned clearances,
and training-estimated chamber-relative working range. No global coordinates.
"""
import numpy as np
from hybrid_floor_park import Park

def constrained(q):
    return bool(abs(q[60])>2.84 and abs(q[64])>1.46)
class Stance(Park):
    def __init__(self,wipe,kind):
        super().__init__(wipe)
        assert kind in ('stance','advance')
        self.kind=kind
        self.saturated=False
        self.turn=wipe._begin_turn
    def request(self,obs,tip,left,root,frame,column,floor):
        if not constrained(obs['joint_pos']):return
        if not (.315<tip[2]-floor<.445 and left[2]>floor+.31 and
                np.linalg.norm(left-tip)>.29 and np.linalg.norm(column-tip[:2])<.032):return
        coord=(frame.T@(np.r_[column,tip[2]]-root))[:2]
        error=coord-self.goal
        if error[0]<.035:return
        return np.clip(error,[0.,0.],[.090,.045]if self.kind=='stance'else[.065,0.])
    def command(self,obs,prev,sample):
        self.saturated=constrained(obs['joint_pos'])
        return super().command(obs,prev,sample)
    def delayed(self,prev,point,sample,reason):
        p=self.wipe.pressure
        if not self.used and self.saturated and p is not None and point[2]-p.floor>.315:
            return
        return self.turn(prev,point,sample,reason)
def install(wipe,kind):
    assert wipe.pressure is None and not hasattr(wipe,'parker')
    helper=Stance(wipe,kind)
    wipe.parker=helper
    wipe._begin_turn=helper.delayed
    wipe._command=helper.command
    return helper

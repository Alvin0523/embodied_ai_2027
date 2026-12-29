"""Bounded support from the adjacent free corridor for the X+ withdrawal."""
import numpy as np
from hybrid_wipe import _fresh,_measured

def steer(q,t,d,remaining,advance):
    if t<84 or d<.012 or q[54]<.278 or q[62]>-.688 or remaining<.009:return 0.
    if advance>.011 or d<.026 and (t<180 or advance>.008):return 0.
    return min(.004,remaining*.22)

class Progress:
    """Allow a slow, loaded withdrawal to finish if it is measurably advancing.

    No command or completion condition is changed. Stop immediately on loss
    of recent evidence after the normal deadline. Never extend later walls.
    """
    def __init__(self, log):
        from collections import deque
        self.history = deque(maxlen=21)
        self.log = log

    def moving(self, phase, age, residual, load, valid, sample):
        ordinary, hard = (520, 840) if phase == 'exit' else (260, 640)
        fresh = (valid and _fresh(sample) and sample['state'] == 'held'
                 and np.isfinite([load, residual]).all() and abs(sample['angle']-load) < .020)
        if not fresh or (self.history and (self.history[-1][0] != phase
                          or self.history[-1][1] != age-4
                          or self.history[-1][2] != sample['tick']-4)):
            self.history.clear()
        if not fresh:
            return False
        self.history.append((phase, age, sample['tick'], residual, sample['angle']))
        if len(self.history) < 21 or not ordinary < age <= hard:
            return False
        if np.ptp([r[4] for r in self.history]) > .003:
            return False
        gain = self.history[0][3]-residual
        recent = self.history[-6][3]-residual
        if phase == 'exit':
            allow = (.012 <= residual < .022 and gain >= .00020 and recent > 0.)
        else:
            allow = (residual < .065 and gain >= .003 and recent >= -.0004)
        if allow:
            self.log.append(dict(phase=phase, tick=sample['tick'], extra=age-ordinary,
                                 remaining=float(residual), progress=float(gain)))
        return allow

    def clear(self, side, t, distance, lag, sample):
        valid = (side.phase == 'clear_x' and not side.faces and side.halt is None
                 and np.linalg.norm(lag) < .025 and side.body_step < .002
                 and side.gate.retained())
        return self.moving('clear_x', t-side.stage, distance, side.load, valid, sample)

    def exiting(self, w, obs, prev, sample, age):
        tips, local, _, _ = _measured(obs)
        p = w.pressure
        tip = tips[1]
        valid = (.060 < tip[2]-p.bottom < .15 and tip[0]-p.origin[0] > .16
                 and np.linalg.norm(tip-tips[0]) > .275
                 and np.linalg.norm(prev[7:10]-local) < .03 and w.gate.retained())
        return self.moving('exit', age, float(tip[0]-p.depart[0]), p.load, valid, sample)


class Departure:
    def __init__(self):
        self.since=None
        self.history=[]
        self.log=[]
        self.progress=None
    def apply(self,w,obs,prev,a,sample):
        if self.progress is not None and w.sides is not None and w.sides.phase=='clear_x':
            w.sides.check_clearance=self.progress.clear
        p=w.pressure
        if (w.sides is not None or p is None or w.failed is not None or
                p.halt is not None or p.phase!='exit' or p.wall_touch is None):return a
        if self.since is None:self.since=w.diag
        age=w.diag-self.since
        grace=(self.progress is not None and age>=440
               and self.progress.exiting(w,obs,prev,sample,age))
        if age>520 and not grace:
            w._fail('no progress exiting first wall')
            hold=prev.copy();hold[16:]=0.
            return hold
        if not (_fresh(sample) and sample['state']=='held' and w.gate.retained()):return a
        tips,local,root,frame=_measured(obs)
        q=obs['joint_pos']
        tip=tips[1]
        dx=float(tip[0]-p.depart[0])
        room=float(tip[1]-p.origin[1]+.18)
        self.history.append(dx)
        if len(self.history)<11:return a
        actual=self.history[-11]-dx
        y=steer(q,age,dx,room,actual)
        if (not y or abs(sample['angle']-p.load)>.030 or
            not (.056<tip[2]-p.bottom<.15) or np.linalg.norm(tip-tips[0])<.275 or
            np.linalg.norm(a[7:10]-local)>.070 or tip[0]-p.origin[0]<.16):return a
        # Approach the adjacent clearance corridor only while withdrawing.
        # Keep the independent normal gap and height conditions for handoff.
        shift=frame@(a[7:10]-local)
        shift[1]=min(shift[1],-y)
        goal=local+frame.T@shift
        a[7:10]=prev[7:10]+np.clip(goal-prev[7:10],-p.rate,p.rate)
        self.log.append(dict(tick=w.diag,phase='exit',remaining=dx,free=room,progress=actual,
                        step_y=float(y),distal=np.asarray(q)[[54,62]].tolist()))
        return a

def install(agent):
    agent.departure=Departure()
    previous=agent._command
    def assisted(obs,prev,sample):
        return agent.departure.apply(agent,obs,prev,previous(obs,prev,sample),sample)
    agent._command=assisted

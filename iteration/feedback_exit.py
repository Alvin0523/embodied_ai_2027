"""Bounded support from the adjacent free corridor for the X+ withdrawal."""
import numpy as np
from hybrid_wipe import _fresh,_measured

def steer(q,t,d,remaining,advance):
    if t<84 or d<.012 or q[54]<.278 or q[62]>-.688 or remaining<.009:return 0.
    if advance>.011 or d<.026 and (t<180 or advance>.008):return 0.
    return min(.004,remaining*.22)

class Departure:
    def __init__(self):
        self.since=None
        self.history=[]
        self.log=[]
    def apply(self,w,obs,prev,a,sample):
        p=w.pressure
        if (w.sides is not None or p is None or w.failed is not None or
                p.halt is not None or p.phase!='exit' or p.wall_touch is None):return a
        if self.since is None:self.since=w.diag
        age=w.diag-self.since
        if age>520:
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

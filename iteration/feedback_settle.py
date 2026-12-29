"""One free-space sponge orientation refinement between the floor and +X wall."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from hybrid_wipe import _fresh,_measured

def heading(m):
    return float(np.arctan2(m[1,1],m[0,1]))

def roll_step(q,measured,requested,spent,adaptive=False):
    goal=heading(requested)
    observed=heading(measured)
    lag=float(R.from_matrix(measured.T@requested).magnitude())
    if not np.isfinite(np.r_[q[[54,60,62,64]],goal,observed,lag,spent]).all():return 0.
    if (adaptive and q[54]<-2.55 and q[62]<-.70 and abs(q[64])<.5 and q[60]<2.88 and
        measured[2,0]>.91 and lag<.155 and .29<observed<.555 and .29<goal<.58):
        return max(0.,min(.026,.58-goal,.156-spent,.574-observed))
    if (q[62]>-.70 or abs(q[64])>1.40 or abs(q[60])>2.885 or measured[2,0]<.88
        or lag>.285 or not .10<observed<.49 or not .10<goal<.63):return 0.
    return max(0.,min(.015,.63-goal,.09-spent,.53-observed))

def compensate(orientation,amount):
    """Pitch around the held tip, preserving its translation exactly."""
    updated=orientation*R.from_rotvec([0.,-amount,0.])
    old=orientation.as_matrix()
    changed=updated.as_matrix()
    pivot=.21*(changed[:,0]-old[:,0])
    return updated,pivot


def pocket_target(w,obs,frame,now,requested):
    """Estimate the carried pad normal from the measured *original* grip."""
    grip=getattr(w.anchor,'closure_orientation',None)
    pitch=getattr(w.anchor,'closure_pitch',0.)
    q=obs['joint_pos']
    if (grip is None or not .035<=pitch<=.125 or q[54]>=-2.65 or
        q[62]>-.56 or abs(q[64])>.60 or not 2.1<q[60]<2.89 or now[2,0]<.89):return None
    normal=R.from_quat(grip).as_matrix()[2,:]
    actual=float((now@normal)[2])
    requested_normal=float((frame@requested.as_matrix()@(normal*[1.,-1.,-1.]))[2])
    # Respect pads already level and short grasps outside this fit.
    if not (.67<normal[0]<.77 and .48<actual<.68 and .49<requested_normal<.67):return None
    return normal,actual,requested_normal,pitch

class Pad:
    def __init__(self,adaptive=False,pivot=False):
        self.pivot=pivot
        self.pitched=0.
        self.adaptive=adaptive
        self.log=[]
        self.spent=0.
    def update(self,w,obs,prior,a,sample):
        p=w.pressure
        if (p is None or p.halt is not None or w.failed is not None or w.sides is not None or
            w.done or p.phase!='settle' or getattr(w,'turning',False) or p.clear is None or
            p.age-p.clear>24 or p.wall is not None or self.spent>=(.156 if self.adaptive else .09)):return a
        if self.adaptive and getattr(getattr(w,'floor_response',None),'requested',False):return a
        if not (_fresh(sample) and sample['state']=='held' and w.gate.retained() and
                abs(sample['angle']-p.load)<.025):return a
        tips,local,root,frame=_measured(obs)
        if not (.079<tips[1,2]-p.bottom<.134 and np.linalg.norm(tips[1]-tips[0])>.285 and
                np.linalg.norm(local-a[7:10])<.054 and np.linalg.norm(tips[1,:2]-p.column)<.058):return a
        now=R.from_quat(obs['eef_quat'][1]).as_matrix()
        requested=R.from_quat(a[10:14])
        commanded=frame@requested.as_matrix()*[1.,-1.,-1.]
        if self.pivot:
            measured=pocket_target(w,obs,frame,now,requested)
            if measured is not None:
                normal,actual,start,pitch=measured
                step=min(.015,max(0.,min(.085,pitch)-self.pitched))
                if step>1.e-5 and start<.649:
                    rot,xyz=compensate(requested,step)
                    target=frame@rot.as_matrix()*[1.,-1.,-1.]
                    after=float((target@normal)[2])
                    new=a[7:10]+xyz
                    if (after>start and R.from_matrix(now.T@target).magnitude()<.235 and
                            np.linalg.norm(new-prior[7:10])<.012 and np.linalg.norm(new-local)<.057 and
                            (rot.inv()*R.from_quat(prior[10:14])).magnitude()<.031):
                        a[7:10]=new
                        a[10:14]=rot.as_quat()
                        self.pitched+=step
                        self.log.append(dict(tick=w.diag,tilt=step,applied=self.pitched,
                                             actual_up=actual,requested_up=after,prior_up=start))
                return a
            if self.pitched>0:return a
        step=roll_step(obs['joint_pos'],now,commanded,self.spent,self.adaptive)
        if not step:return a
        update=requested*R.from_rotvec([step,0.,0.])
        after=frame@update.as_matrix()*[1.,-1.,-1.]
        # Pure local shaft rotation leaves the measured tip still.
        if not (heading(commanded)<heading(after)<.635 and
                (update.inv()*R.from_quat(prior[10:14])).magnitude()<.03 and
                R.from_matrix(now.T@after).magnitude()<.305):return a
        self.spent+=step
        a[10:14]=update.as_quat()
        self.log.append(dict(tick=w.diag,measured=heading(now),prior=heading(commanded),
                           requested=heading(after),roll=step,spent=self.spent))
        return a

def install(w,adaptive=False,pivot=False):
    w.flat_pad=Pad(adaptive,pivot)
    prev=w._command
    def cmd(obs,prior,sample):
        a=prev(obs,prior,sample)
        return w.flat_pad.update(w,obs,prior,a,sample)
    w._command=cmd
    return w

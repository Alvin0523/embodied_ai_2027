"""Measured standoff correction above the chamber before V3 roll and press.

Public dual-arm frame, old interior grasp, live finger/load evidence and
camera alignment only. Horizontal motion acts in the current robot frame.
The GR00T transport, pressure, roll and face controllers stay unchanged.
"""
import json
from pathlib import Path
import numpy as np

from hybrid_wipe import _measured,_fresh


def limit(v,n):
    return v*min(1.,n/max(np.linalg.norm(v),1.e-9))


class Park:
    def __init__(self,wipe):
        data=json.loads(Path('out/recheck/hybrid-sponge/floor-fit.json').read_text())
        assert data['split']=='train' and data['clear']>=20
        self.goal=np.array(data['target'])
        self.wipe=wipe
        self.previous=wipe._command
        self.active=self.used=False
        self.events=[]
        self.log=[]

    def request(self,obs,tip,left,root,frame,column,floor):
        # Only a loaded hand with two measured distal hard stops. Work
        # inside the upper, clear part of the approach before reaching the lip.
        g=obs['joint_pos']
        if not (abs(g[60])>2.84 and abs(g[64])>1.46):return
        if not (.340<tip[2]-floor<.397 and left[2]>floor+.31 and
                np.linalg.norm(left-tip)>.29 and np.linalg.norm(column-tip[:2])<.032):return
        coord=(frame.T@(np.r_[column,tip[2]]-root))[:2]
        change=coord-self.goal
        if change[0]<.035:return
        # Use a short step toward the central forward envelope and its
        # conservative lateral edge, keeping Y left-positive.
        return np.clip(change,[0.,0.],[.090,.045])

    def begin(self,obs,sample,tip,left,root,frame):
        w=self.wipe
        p=w.pressure
        delta=self.request(obs,tip,left,root,frame,p.column,p.floor)
        if delta is None:return
        self.active=self.used=True
        self.root=self.last=root.copy()
        self.frame=frame.copy()
        self.reference=root+frame@np.r_[delta,0.]
        self.z=tip[2]
        self.left_z=left[2]
        self.load=sample['angle']
        self.settled=self.missing=self.rounds=0
        self.moving=True
        self.events.append(dict(tick=w.diag,event='begin',shift=delta.tolist(),
                                origin=root.tolist(),goal=self.reference.tolist(),column=p.column.tolist()))
        w._stage('park')

    def command(self,obs,prev,sample):
        w=self.wipe
        p=w.pressure
        if ((self.used and not self.active) or p is None or w.failed is not None
                or w.done or w.sides is not None):
            return self.previous(obs,prev,sample)
        fresh=bool(_fresh(sample) and w.gate.retained() and sample['state']=='held')
        tips,local,root,frame=_measured(obs)
        tip,left=tips[1],tips[0]
        if not self.active:
            if (p.armed and p.phase=='lower' and not getattr(w,'turning',False)
                    and p.touch is None and fresh):
                self.begin(obs,sample,tip,left,root,frame)
            if not self.active:return self.previous(obs,prev,sample)
        out=prev.copy()
        out[15]=-1.
        out[16:]=0.
        self.rounds+=1
        self.missing=0 if fresh else self.missing+1
        err=(frame.T@(self.reference-root))[:2]
        remaining=np.linalg.norm(err)
        movement=np.linalg.norm(root-self.last)
        self.last=root.copy()
        w.last=tip.copy()
        w.last_root=root.copy()
        lateral=p.column-tip[:2]
        xy=np.linalg.norm(lateral)
        clearance=tip[2]-p.floor
        fail=None
        if sample['state']=='lost' or self.missing>=4 or abs(sample['angle']-self.load)>.030:
            fail='grip'
        elif (np.linalg.norm(local-prev[7:10])>.105 or xy>.065 or clearance<.285
                or abs(self.z-tip[2])>.055 or np.linalg.norm(self.frame-frame)>.12):
            fail='tracking'
        elif left[2]<max(self.left_z-.05,p.floor+.265) or np.linalg.norm(left-tip)<.26:
            fail='left clearance'
        elif movement>.030 or np.linalg.norm(root-self.root)>.120 or self.rounds>72:
            fail='movement bound'
        if fail is not None:
            self.active=False
            self.events.append(dict(tick=w.diag,event='stop',reason=fail))
            w._fail('park '+fail)
            return out
        if not fresh:
            self.settled=0
            return out
        v=np.zeros(2)
        # Prevent wheel pulses on a small rebound after the first stop.
        # The tighter independent five-sample settle check still applies.
        if remaining<=.009:self.moving=False
        elif remaining>=.013:self.moving=True
        if self.moving:
            v=limit(2.4*err,.075)*np.clip((.055-xy)/.027,0.,1.)
        stable=remaining<.011 and movement<.002 and xy<.024 and not v.any()
        self.settled=self.settled+1 if stable else 0
        self.log.append(dict(tick=w.diag,moved=float(np.linalg.norm(root-self.root)),root=root.tolist(),
                             remaining=float(remaining),speed=v.tolist(),error=float(xy),clearance=float(clearance),
                             left=float(np.linalg.norm(left-tip)),jaw=sample['angle'],
                             distal=np.asarray(obs['joint_pos'])[[60,62,64]].tolist()))
        if self.settled>=5:
            self.active=False
            p.initial=tip.copy()
            p.last=tip.copy()
            p.down=p.age
            p.still=p.good=p.missing=0
            p.load=sample['angle']
            w._stage('lower_after_park')
            self.events.append(dict(tick=w.diag,event='settled',remaining=float(remaining),
                                    move=float(np.linalg.norm(root-self.root))))
            return out
        # Feed forward one control interval and correct from actual world
        # fingertip position. Do not integrate through a position tracking error.
        shift=frame.T@np.r_[.18*lateral,.13*(self.z-tip[2])]
        shift[:2]-=.08*v
        desired=np.clip(prev[7:10]+shift,local-[.066,.066,.033],local+[.066,.066,.033])
        out[7:10]+=np.clip(desired-prev[7:10],-p.rate,p.rate)
        x,y=v
        out[16:]=[x-y,x+y,x+y,x-y]
        return out


def install(wipe):
    """Attach once before the first predict. Exposes events and log for audit."""
    assert wipe.pressure is None and not hasattr(wipe,'parker')
    helper=Park(wipe)
    wipe.parker=helper
    wipe._command=helper.command
    return helper

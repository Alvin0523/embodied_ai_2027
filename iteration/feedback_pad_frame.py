"""Stabilize a learned contact pose in the local world as the base settles.

Every motion adjustment uses the live wrist transform and current grip checks.
Only apply corrections in free space. Freeze on contact or tracking loss.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_roll import LiveWipe as Original
from hybrid_wipe import _measured, _fresh
from hybrid_wipe_v2 import _roll

def compensate(frame,direction,local_jaw,cap=.20):
    # Keep the target on the gripper's current roll branch; delta is a
    # heading error, never a displacement or an episode-indexed action.
    world=frame@local_jaw
    error=np.arctan2(world[0]*direction[1]-world[1]*direction[0],world[:2]@direction[:2])
    yaw=float(np.clip(error,0.,cap))
    return frame.T@Rotation.from_rotvec([0.,0.,yaw]).apply(world),yaw

def shaft_correction(a,local,frame,actual,goal):
    requested=frame@Rotation.from_quat(a[10:14]).as_matrix()
    axis=requested[:,0]
    # Loaded arm may deflect while approaching. Translate about the measured
    # pad contact point as orientation changes, keeping both steps bounded.
    tracking=np.arccos(np.clip(actual@axis,-1.,1.))
    cross=np.cross(axis,goal)
    theta=np.arctan2(np.linalg.norm(cross),axis@goal)
    if not .004<theta<.22 or tracking>.22:return None
    step=min(.012,theta)
    change=Rotation.from_rotvec(step*cross/np.linalg.norm(cross)).as_matrix()
    nxt=change@requested
    pos=a[7:10]+.21*(frame.T@(nxt[:,0]-axis))
    if np.linalg.norm(pos-local)>.068:return None
    return pos,Rotation.from_matrix(frame.T@nxt).as_quat(),float(step)

class LiveWipe(Original):
    def __init__(self,*args,worldmode='jaw',**kw):
        super().__init__(*args,tracking=True,**kw)
        assert worldmode in ('jaw','shaft','load','depth')
        f=json.loads(Path('out/recheck/field/pad-frame-v1.json').read_text())
        assert f['kind']=='train' and f['episodes']>=50 and f['quantiles'][-1]==90
        self.mode_world=worldmode
        if worldmode=='depth':
            from feedback_near_depth import Surface
            self.surface=Surface()
            self.mode_world='load'
        self.ref_jaw=self.target.copy()
        self.world_jaw=np.asarray(f['jaw'][-1])
        self.world_shaft=np.asarray(f['shaft'][-1])
        self.frame_log=[]
        # Keep the learned trigger. Small remaining errors belong to the
        # continuous correction, particularly after a partially corrected roll.
        self.yaw=0.
    def _command(self,obs,prev,sample):
        active=(self.sides is None and self.failed is None and not self.done and
                _fresh(sample) and self.gate.retained())
        if active and not self.attempted and (self.align is not None or self.pressure is not None):
            _,_,_,frame=_measured(obs)
            self.target,self.yaw=compensate(frame,self.world_jaw,self.ref_jaw)
        if self.mode_world=='load':
            p=self.pressure
            if p is not None and p.phase in ('lower','seat'):
                # Ten samples span 36 ticks (0.72 s at 50 Hz). Preserve the
                # original overload checks, angle limits and maximum dwell.
                p.press_min=10
            if self.sides is not None and self.sides.phase in ('approach','contact'):
                self.sides.hold_ticks=max(44,getattr(self.sides,'hold_ticks',32))
        a=super()._command(obs,prev,sample)
        p=self.pressure
        if (hasattr(self,'surface') and active and self.failed is None and p is not None
                and self.sides is None and p.phase in ('wall','dwell','exit','settle')):
            tips,local,_,frame=_measured(obs)
            a=self.surface.update(self,obs,prev,a,sample,tips,local,frame)
        if (not active or self.turning or self.failed is not None or p is None or self.sides is not None
                or p.phase not in ('lower','lift','settle') or abs(sample['angle']-p.load)>.030):
            return a
        tip,local,root,frame=_measured(obs)
        height=tip[1,2]-p.floor
        if height<.070 or height>.30 or np.linalg.norm(a[7:10]-local)>.068:return a
        actual=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()
        axis=actual[:,0]
        rec=dict(tick=self.diag,phase=p.phase,heading=float(np.arctan2(frame[1,0],frame[0,0])),
                 yaw=self.yaw,axis=axis.tolist(),jaw=actual[:,1].tolist(),angle=sample['angle'])
        if self.mode_world in ('shaft','load') and self.yaw>.002:
            val=shaft_correction(a,local,frame,axis,self.world_shaft)
            if val is not None:a[7:10],a[10:14],rec['swing']=val
        self.frame_log.append(rec)
        return a

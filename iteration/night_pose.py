"""Early, bounded base feedback for a learned GR00T opening policy.

Inputs are public joints, both wrist poses and the current action proposal.
The calibration file contains population statistics, never scene identifiers.
Preserve the nominal policy when pose estimates disagree or approach ends.
"""
from pathlib import Path
import numpy as np
import json
from scipy.spatial.transform import Rotation
from tray_geometry import transform,arms

GOAL=Path('out/recheck/night-alignment/goal.json')
WHEELS=np.array([[1.,-1.,-1.],[1.,1.,1.],[1.,1.,-1.],[1.,-1.,1.]])
def measured(obs):
    q=np.asarray(obs['joint_pos'])
    p=np.asarray(obs['eef_pos'])
    r=np.asarray(obs['eef_quat'])
    if q.shape!=(77,) or p.shape!=(2,3) or r.shape!=(2,4):return
    if not all(np.isfinite(x).all() for x in (q,p,r)):return
    if np.max(np.abs(np.linalg.norm(r,axis=1)-1))>.02:return
    links=np.stack([transform(q,chain) for chain in arms])
    # The service reports a fixed local half turn with respect to link 7.
    rot=(Rotation.from_quat(r).as_matrix()*np.array([1.,-1.,-1.]))@links[:,:3,:3].transpose(0,2,1)
    xyz=p-(rot@links[:,:3,3:])[...,0]
    yaw=np.arctan2(rot[:,1,0],rot[:,0,0])
    if (np.linalg.norm(xyz[0]-xyz[1])>.010 or np.abs(np.diff(yaw)).max()>.017 or
            np.min(rot[:,2,2])<.99):return
    return np.r_[xyz.mean(0)[:2],np.mean(yaw)]

def small(e,width):return np.sign(e)*np.maximum(np.abs(e)-width,0.)

class Assist:
    def __init__(self,mode,calibration=None):
        if mode not in ('plain','yaw','xy','approach'):raise ValueError(mode)
        self.mode=mode
        if calibration is None:calibration=json.loads(GOAL.read_text())
        self.target=np.array(calibration['center'],float)
        self.scale=np.array(calibration['spread'],float)
        assert self.target.shape==self.scale.shape==(3,) and np.all(self.scale>0)
        self.first=None
        self.disabled=False
        self.audit=[]

    def act(self,obs,out,t,transferred):
        if self.disabled or transferred or t>=160:
            self.disabled=True
            return out
        z=measured(obs)
        if z is None:
            self.disabled=True
            self.audit.append(dict(t=t,invalid=True))
            return out
        if self.first is None:self.first=z
        dyaw=self.target[2]-z[2]
        init=self.target[2]-self.first[2]
        # Protect starts already in range or lying outside the observed workspace.
        applicable=bool(.70*self.scale[2]<init<.25 and abs(dyaw)<.28)
        delta=np.zeros(3)
        if applicable:
            delta[2]=np.clip(1.85*small(dyaw,.2*self.scale[2]),-.14,.14)
            c,s=np.cos(z[2]),np.sin(z[2])
            xy_rot=np.array([[c,-s],[s,c]])
            vel=out[0,16:]@WHEELS/4
            before=self.target[:2]-z[:2]
            if np.linalg.norm(before)<.34 and np.linalg.norm(z[:2]-self.first[:2])>.63:
                projected=before-.10*(xy_rot@vel[:2])
                pos=small(projected, self.scale[:2]*.85)
                adjust=xy_rot.T@pos*1.8
                delta[:2]=adjust*min(1.,.145/max(np.linalg.norm(adjust),1.e-9))
            # Fade out before contact. Do not carry a new base correction into a grasp.
            delta*=np.clip((160-t)/24,0,1)
        applied=delta.copy()
        if self.mode=='plain':applied[:]=0.
        if self.mode=='yaw':applied[:2]=0.
        if self.mode=='xy':applied[2]=0.
        if not np.any(applied):
            changed=out
        else:
            changed=out.copy()
            changed[:4,16:]+=WHEELS@applied
        self.audit.append(dict(t=int(t),pose=z.tolist(),eligible=applicable,
            original=out[0,16:].tolist(),shadow=delta.tolist(),applied=applied.tolist()))
        return changed

class Steer:
    def __init__(self,nominal,mode):
        self.nominal=nominal
        self.adjust=Assist(mode)
    def __getattr__(self,key):return getattr(self.nominal,key)
    def step(self,model,obs):
        t=4*len(model.cmd)
        out=self.nominal.step(model,obs)
        ended=model.authorized or model.transfer is not None or (len(model.transition)>1 and min(model.transition[-2:])>.5)
        changed=self.adjust.act(obs,out,t,ended)
        # Guarded.predict records the executed action before the next observation.
        assert np.array_equal(changed[:,:16],out[:,:16]) and np.isfinite(changed).all()
        return changed


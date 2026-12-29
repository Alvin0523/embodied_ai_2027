"""Right-hand under-bar proposal. No robot command or simulator query.
Construct once per attempt. observe() consumes only public wrist and joint
measurements at the four-tick cadence. The result is a bounded world-vertical
pose residual from the current measurement, never an increment to integrate.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

FILE=Path('out/recheck/claude-evidence/under-fit.json')

def pads(q,w,quat,robot):
    """Public pose of the right hand's inner distal pad and its long axis."""
    a=np.asarray(q,dtype=float)
    out=np.asarray(w,dtype=float)
    rot=np.asarray(quat,dtype=float)
    n=len(a)
    if (a.shape!=(n,77) or out.shape!=(n,2,3) or rot.shape!=(n,2,4)
        or not (np.isfinite(a).all() and np.isfinite(out).all() and np.isfinite(rot).all())
        or np.max(abs(np.linalg.norm(rot,axis=-1)-1))>.02):
        raise ValueError("invalid public measurements")
    # The measured FrameTransformer has a fixed local half turn about X.
    wrist=Rotation.from_quat(rot[:,1]).as_matrix()*[1.,-1.,-1.]
    def turn(x):
        m=np.tile(np.eye(4),(len(x),1,1))
        m[:,0,0]=m[:,1,1]=np.cos(x)
        m[:,1,0]=np.sin(x);m[:,0,1]=-m[:,1,0]
        return m
    H,G,A,B=np.asarray(robot['transforms'])
    f=H@turn(a[:,70])@G@A@turn(a[:,75])@B
    pieces=np.asarray(robot['pieces'])
    offset=pieces[np.argmax(np.ptp(pieces[:,:,0],axis=1))].mean(0)
    local=(f[:,:3,:3]@offset)+f[:,:3,3]
    return out[:,1]+(wrist@local[:,:,None])[:,:,0],(wrist@f[:,:3,:1])[:,:,0]

class UnderBar:
    """An optional single-pass precursor. Observe only during opening approach.

    A prediction applies to the right hand before contact. Confidence is the
    a relative height-outlier indicator. It is not a calibrated success
    probability. Corridor exit and closed jaws fail shut.
    """
    def __init__(self,fit=None):
        record=json.loads(FILE.read_text()) if fit is None else fit
        if record['split']!='train' or record['format']!=1:
            raise ValueError("unexpected under-bar data")
        self.robot=record.get('robot')
        self.center=np.asarray(record['center'])
        self.profile=np.asarray(record['profile'])
        if (self.profile.shape!=(7,6) or not np.isfinite(self.profile).all()
                or np.any(np.diff(self.profile[:,0])<=0)):
            raise ValueError("invalid under-bar profile")
        self.last=None
        self.entered=False
        self.finished=False

    @staticmethod
    def _none(reason):
        return dict(active=False,hand=None,reason=reason,dz=0.,confidence=0.,
                    gap=None,target_z=None,measured=None)

    def observe(self,obs):
        if self.finished:return self._none('passed')
        try:
            q=np.asarray(obs['joint_pos'])
            p,u=pads(q[None],np.asarray(obs['eef_pos'])[None],np.asarray(obs['eef_quat'])[None],self.robot)
        except (KeyError,TypeError,ValueError,IndexError):
            self.finished=True
            return self._none('invalid')
        return self._step(p[0],u[0],max(abs(float(q[69])),abs(float(q[65]))))

    def _step(self,p,axis,jaw):
        if self.finished:return self._none('passed')
        prev=self.last
        self.last=p.copy()
        gap=float(self.center[1]-p[1])
        off=abs(p[0]-self.center[0])
        result=self._none('out_of_range')
        result.update(measured=p.tolist(),gap=gap)
        if jaw>.1 or (self.entered and (gap>.10 or p[1]<prev[1]-.002)) or (off<.115 and gap<.04 and abs(p[2]-self.center[2])<.125):
            self.finished=True
            result['reason']='contact_zone'
            return result
        if prev is None or off>.075 or not (.04<=gap<=.089) or axis[1]<.90:
            return result
        v=p-prev
        if not (.002<=v[1]<=.04 and abs(v[0])<.018 and -.035<v[2]<.012):
            result['reason']='no_forward_approach'
            return result
        # Compare one forward sample of motion to the TRAIN distribution.
        # Allow full descent already in progress. Anticipate half a step of
        # premature lift only within the final 6 cm of the learned trajectory.
        self.entered=True
        projected=max(.04,gap-v[1])
        grid=self.profile[:,0]
        z50,z75,z90=(float(np.interp(projected,grid,self.profile[:,j]))for j in (3,4,5))
        next_z=p[2]+min(0.,v[2])+.50*max(0.,v[2])*(gap<.060)
        residual=float(next_z-z50)
        result['target_z']=z50
        if p[2]>self.center[2]+.070 or next_z<=z90:
            result['reason']='aligned_or_outlier'
            return result
        result.update(active=True,hand=1,reason='high_approach',
                      dz=-min(.020,residual),
                      confidence=float(np.clip(.75+.25*(next_z-z90)/max(.005,z90-z75),.75,1.)))
        return result


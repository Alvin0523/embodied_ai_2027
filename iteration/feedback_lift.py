"""Conditional wrist rotation from TRAIN lifts, with measured tracking limits."""
import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
def feat(p,q,dz,mode):
    # Relative elevation drives the regression, no replay clock at inference.
    s=np.asarray(dz).reshape(-1,1)/.4
    a=np.concatenate([s,s*s],1)
    if mode=='height':return a
    pose=np.concatenate([q.reshape(-1,9),5*(p-[.35,-.30,1.])],1)
    return np.concatenate([a,s*pose,.5*s*s*pose],1)

class Lift:
    def __init__(self,mode):
        f=json.loads(Path('out/recheck/field/lift-orientation-v1.json').read_text())
        assert f['split']=='train' and f['episodes']==747 and f['folds']==5
        assert mode in ('pose','height','gentle','limited','adaptive')
        self.mode=mode
        self.reg='height' if mode=='height' else 'pose'
        self.w=np.array(f['models'][self.reg]['weights'])
        self.speed=f['speed'][0 if mode=='gentle' else 1]
        self.Q0=None
        self.log=[]

    def predict(self,obs,old,intended,base):
        frame=base[:3,:3]
        now=frame.T@(obs['eef_pos'][1]-base[:3,3])
        present=frame.T@(R.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.])
        prev=R.from_quat(old[10:14]).as_matrix()
        if self.Q0 is None:
            self.Q0=prev.copy()
            self.start=old[7:10].astype(float)
        err=float(np.linalg.norm(old[7:10]-now))
        angle=float(R.from_matrix(prev@present.T).magnitude())
        # The state and orientation are both in the moving base.
        step=intended-old[7:10]
        cap=self.speed*np.clip((.080-err)/.04,.18,1.)
        if self.mode in ('adaptive','gentle'):
            cap*=np.clip((.88-angle)/.48,.25,1.)
        p=old[7:10]+step*min(1.,cap/max(1.e-8,np.linalg.norm(step)))
        dz=float(np.clip(p[2]-self.start[2],0.,.41))
        delta=feat(self.start[None],self.Q0[None],dz,self.reg)[0]@self.w
        if self.mode=='limited':delta*=0.
        delta*=min(1.,.88/max(1.e-8,np.linalg.norm(delta)))
        goal=R.from_rotvec(delta).as_matrix()@self.Q0
        turn=R.from_matrix(goal@prev.T).as_rotvec()
        turn*=min(1.,.058/max(1.e-8,np.linalg.norm(turn)))
        rot=R.from_rotvec(turn).as_matrix()@prev
        self.log.append(dict(rise=dz,angle_rad=angle,position_error=err,axis=present[:,1].tolist(),
                              estimate=delta.tolist(),speed_cap=float(cap),observed=now.tolist()))
        return p,R.from_matrix(rot).as_quat()

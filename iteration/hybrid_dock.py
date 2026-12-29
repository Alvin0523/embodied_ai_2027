"""Align to the measured TRAIN start before the learned approach. Public observations only."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from g1_world_codec import observe, _fk

MODEL = Path('out/recheck/dock/train.json')

def fit():
    x=np.load('out/recheck/claude-evidence/diversity-train.npz')
    assert len(np.unique(x['episode']))==802 and x['times'][0]==0
    assert str(x['bar'])=='0a35daa0d215fb1d9e2a930d286858cfbcf3c0afe396f3cd1f2e02c740994611'
    s,_=observe(x['q'][:,0],x['w'][:,0],x['r'][:,0])
    start=s[:,-4:].astype(float)
    assert np.ptp(start,axis=0).max()<1e-5
    target=np.median(start,axis=0)
    data=dict(split='train',n=len(start),index=str(x['bar']),pose=[*target[:2],np.arctan2(target[3],target[2])])
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    MODEL.write_text(json.dumps(data,indent=2))
    print(data)

def measure(obs):
    q=obs['joint_pos']
    _,b,p,r=observe(q,obs['eef_pos'],obs['eef_quat'],return_sides=True)
    if (np.linalg.norm(p[0]-p[1])>.005 or np.linalg.norm(r[0]-r[1])>.015
        or b[2,2]<.995 or not np.isfinite(b).all()):
        raise ValueError('inconsistent bilateral pose')
    return np.r_[b[:2,3],np.arctan2(b[1,0],b[0,0])]

def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))

def hold(q):
    t=_fk(np.asarray(q,dtype=float))
    quat=Rotation.from_matrix(t[:,:3,:3]).as_quat()
    # Select the same quaternion hemisphere for consecutive target frames.
    quat*=np.where(quat[:,1:2]>0,-1.,1.)
    return np.r_[np.c_[t[:,:3,3],quat].flatten(),1.,1.]

class Dock:
    def __init__(self,policy,mode):
        ref=json.loads(MODEL.read_text())
        assert ref['split']=='train' and ref['n']==802
        assert mode in ('full','yaw')
        self.mode=mode
        self.goal=np.array(ref['pose'])
        self.policy=policy
        self.commands=[]
        self.samples=[]
        self.stopping=False
        self.settled=0
        self.done=False
        self.reason=None
        self.last=None
        self.target=None

    @property
    def ticks(self):return 4*len(self.commands)

    def predict(self,obs):
        if self.done:return self.policy.predict(obs)
        if self.target is None:self.target=hold(obs['joint_pos'])
        try:
            pose=measure(obs)
        except (ValueError,FloatingPointError):
            self.reason='bilateral check failed'
            pose=None
        vel=np.zeros(3)
        if pose is not None:
            err=self.goal-pose
            err[2]=wrap(err[2])
            dist=np.linalg.norm(err[:2])
            if dist>.22 or abs(err[2])>.32:self.reason='outside start envelope'
            if self.mode=='yaw':err[:2]=0.
            angle=pose[2]
            c,s=np.cos(angle),np.sin(angle)
            e=np.r_[np.array([[c,s],[-s,c]])@err[:2],err[2]]
            # Avoid hunting at the edge of the wheel dead zone. Stop inside
            # the inner bounds and require three low-motion observations.
            tol_xy,tol_yaw=(.006,.011) if self.stopping else (.0045,.007)
            self.stopping=close=np.linalg.norm(e[:2])<tol_xy and abs(e[2])<tol_yaw
            quiet=self.last is not None and np.linalg.norm(pose[:2]-self.last[:2])<.002 and abs(wrap(pose[2]-self.last[2]))<.0055
            stalled=self.last is not None and abs(wrap(pose[2]-self.last[2]))<.003
            self.last=pose.copy()
            self.settled=self.settled+1 if close and quiet else 0
            self.samples.append(dict(tick=self.ticks,pose=pose.tolist(),mm=float(dist*1000),deg=float(np.degrees(err[2]))))
            if self.settled>=3 and not self.reason:
                self.done=True
                print('Dock ready',self.samples[-1],flush=True)
                return self.policy.predict(obs)
            if self.ticks>=152:self.reason='start alignment timeout'
            if not self.reason and not close:
                vel[:2]=e[:2]*min(4.,.18/max(1.e-8,np.linalg.norm(e[:2])))
                # Static wheel friction blocked convergence at 0.054 rad/s.
                # Compensate only while the last measured increment is small.
                n=np.linalg.norm(e[:2])
                if n<.0045:vel[:2]=0.
                elif n<.008 and quiet:vel[:2]=.032*e[:2]/n
                if abs(e[2])>=.007:
                    vel[2]=np.sign(e[2])*min(.30,max(.12 if stalled else .0,6.*abs(e[2])))
        x,y,w=vel
        out=np.tile(np.r_[self.target,x-y-w,x+y+w,x+y-w,x-y+w].astype('f'),(16,1))
        self.commands.append(out[:4].copy())
        if self.ticks%20==4:print('Dock',self.samples[-1:] or self.reason,vel,flush=True)
        return out

if __name__=='__main__':fit()

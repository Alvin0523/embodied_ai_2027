"""Estimate gripped part center throughout visual servoing. TRAIN-only pose model."""
from pathlib import Path
from collections import deque
import numpy as np
import json
from scipy.spatial.transform import Rotation

MODEL=Path('out/recheck/hybrid-sponge/drop/proposal.json')
class GraspFrame:
    def __init__(self,old,alpha):
        z=json.loads(MODEL.read_text())
        assert z['split']=='train' and z['episodes']==365 and z['mode']==3
        self.W=np.array(z['W'])
        self.old=old.copy()
        self.alpha=alpha
        self.cap=float(z['p90'])
        self.recent=deque(maxlen=4)
        self.log=[]

    def estimate(self,R,g):
        x=np.r_[1.,R.T.ravel(),(g-1.59)*20.]
        offset=-.26*R[:,0]+x@self.W
        delta=offset-R@self.old
        # Preserve original vertical calibration. Give the existing two-camera
        # tracker an updated grasp-to-part vector in the hand frame.
        delta[2]=0.
        delta*=min(self.alpha,self.cap/max(1.e-9,np.linalg.norm(delta)))
        return R.T@delta

    def process(self,obs,rim):
        g=float(obs['gripper_pos'][1])
        if not 1.4<g<1.66 or not np.isfinite(obs['eef_quat']).all():
            self.recent.clear()
            return
        R=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
        self.recent.append(self.estimate(R,g))
        if len(self.recent)<self.recent.maxlen:return
        d=np.median(self.recent,axis=0)
        spread=np.linalg.norm(np.stack(self.recent)-d,axis=1).max()
        if spread>.009:return
        change=self.old+d-rim.offset
        # Bound the change in landmark estimate for a single query. All
        # command gains, visual locks and measured release checks stay active.
        new=rim.offset+change*min(1.,.004/max(1.e-9,np.linalg.norm(change)))
        if np.linalg.norm(new-self.old)>self.cap+.001:return
        rim.offset=new
        self.log.append([len(rim.log),*map(float,R@(new-self.old)),float(spread),
                         int(rim.active),int(len(rim.history)>=3)])

def install(policy,alpha):
    assert not hasattr(policy,'_drop_nudge') and policy.pack_mode=='original'
    frame=GraspFrame(policy.rim.offset,alpha)
    normal=policy.pack
    def pack(obs,raw,arm):
        if not policy.drop_gate.dropped:frame.process(obs,policy.rim)
        return normal(obs,raw,arm)
    policy.pack=pack
    return frame

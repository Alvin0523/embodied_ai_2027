"""Learned pose-in-hand feedback using simultaneous public views and grip memory."""
from collections import deque
import json
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_memory_fit import D,xfeatures
from g1_world_codec import observe

class Remember:
    def __init__(self,policy,mode):
        fit=json.loads((D/'memory-v1.json').read_text())
        assert fit['split']=='train' and fit['episodes']==365 and fit['folds']==5
        self.w=np.array(fit['W'])
        self.center=np.array(fit['mu'])
        self.frame=int(fit['grasp_sample'])
        self.bias=np.array(fit['camera_bias'])
        self.prior=policy.rim.offset.copy()
        self.recent=deque(maxlen=4)
        self.obs=deque(maxlen=140)
        self.record=None
        self.log=[]
        self.mode=mode
        self.near=None
        self.correction=np.zeros(2)
        assert mode in ('memory','calibrated','tight','wide')
        self.alpha=.94 if mode!='wide' else .72

    @staticmethod
    def read(obs):
        R=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
        return obs['eef_pos'][1].copy(),R

    def remember(self,obs,t):
        self.obs.append((t,*self.read(obs)))

    def update(self,policy,obs):
        rim=policy.rim
        if self.record is None:
            t=policy.grasp_tick
            self.record=next(((p,R) for tick,p,R in self.obs if tick==t+self.frame),None)
        g=float(obs['gripper_pos'][1])
        self.correction[:]=0.
        if (self.record is None or not 1.4<g<1.66 or policy.drop_gate.dropped
                or not np.isfinite(obs['eef_quat']).all()):
            self.recent.clear()
            return
        p0,r0=self.record
        p,R=self.read(obs)
        if np.linalg.norm(p0-.26*r0[:,0]-self.center)>.125:return
        x=xfeatures(p0,r0,R,g,self.center)
        residual=x@self.w
        if not np.isfinite(residual).all() or np.linalg.norm(residual)>.14:return
        obj=residual+np.array([-.26,0.,0.])
        delta=R@(obj-self.prior)
        delta[2]=0.
        scale=min(self.alpha,.049/max(np.linalg.norm(delta),1.e-8))
        self.recent.append(R.T@delta*scale)
        if len(self.recent)<self.recent.maxlen:return
        med=np.median(self.recent,axis=0)
        if np.max(np.linalg.norm(self.recent-med,axis=1))>.010:return
        step=self.prior+med-rim.offset
        corrected=rim.offset+step*min(1.,.005/max(1.e-8,np.linalg.norm(step)))
        if np.linalg.norm(corrected-self.prior)>.050:return
        rim.offset=corrected
        if self.mode!='memory':
            _,b=observe(obs['joint_pos'],obs['eef_pos'],obs['eef_quat'])
            self.correction[:]=b[:2,:2].T@self.bias
        self.log.append(dict(tick=4*len(policy.cmd),previous=p+R@self.prior,predicted=p+R@obj,
            effective=p+R@corrected,rotated_bias=self.correction.copy(),seen=bool(rim.active)))

def install(policy,mode):
    assert policy.pack_mode=='original' and not hasattr(policy,'_drop_nudge')
    effect=Remember(policy,mode)
    raw_predict,raw_pack=policy.predict,policy.pack
    rim=policy.rim
    read=rim.tracker.update
    # Small residuals must settle before release. Keep load, height, speed
    # and independent camera support checks in the original gate.
    if mode=='tight':rim.tol=min(rim.tol,.031)
    if mode=='calibrated':rim.tol=min(rim.tol,.039)

    def predict(obs):
        if policy.carry_tick is None:effect.remember(obs,4*len(policy.cmd))
        return raw_predict(obs)
    def pack(obs,raw,arm):
        effect.update(policy,obs)
        return raw_pack(obs,raw,arm)
    def target(rgb,q):
        candidate=read(rgb,q)
        return candidate+effect.correction if candidate is not None else None
    policy.predict=predict
    policy.pack=pack
    rim.tracker.update=target
    return effect

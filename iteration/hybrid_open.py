"""Vertical refinement of a learned pre-contact wrist proposal using training pad heights.

Only the high right-hand approach may be affected. Wrist orientation, base
commands and both grippers stay with the learned controller.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from hybrid_under import UnderBar
from g1_world_codec import observe

def correction(obs, action, prediction, mode):
    """Return a bounded residual on the unmodified network proposal, in its root frame."""
    assert mode in ('soft','project')
    assert prediction['active'] and prediction['hand']==1 and -.02001<=prediction['dz']<0
    if action[15]<0:return 0.,None
    wrist=np.asarray(obs['eef_pos'])[1]
    q=obs['joint_pos']
    _,root=observe(q,obs['eef_pos'],obs['eef_quat'])
    point=np.asarray(prediction['measured'])
    R=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
    U=root[:3,:3]
    if U[2,2]<.997:return 0.,None
    future=U@action[7:10]+root[:3,3]+U@Rotation.from_quat(action[10:14]).as_matrix()@R.T@(point-wrist)
    advance=float(future[2]-point[2])
    if not np.isfinite(advance) or advance<-.018:return 0.,advance
    # Account for descent already present in the predicted command. The stronger
    # version also compensates upward motion that would miss the bar.
    need=max(0.,float(-prediction['dz'])+min(advance,0.))
    if mode=='project':need+=max(0.,advance)
    shift=-min(need,.020 if mode=='soft' else .048)
    return shift,advance

class Refine:
    def __init__(self,spatial,mode='soft'):
        self.original=spatial
        self.mode=mode
        self.under=UnderBar()
        self.log=[]

    def __getattr__(self,name):
        return getattr(self.original,name)

    def step(self,policy,obs):
        import torch
        out=self.original.step(policy,obs)
        if policy.authorized or policy.transfer is not None or self.under.finished:return out
        hit=self.under.observe(obs)
        if not hit['active']:return out
        tick=4*(len(policy.cmd)-1)
        shift,advance=correction(obs,out[0],hit,self.mode)
        self.log.append(dict(tick=tick,mode=self.mode,change=shift,advance=advance,**hit))
        if shift==0.:return out
        assert out.shape==(16,20) and (out[:4,15]>0).all()
        out=out.copy()
        out[:4,9]+=shift
        # Guarded.predict may still replace this proposal on visual transfer.
        policy.cmd[-1]=torch.from_numpy(out[:4].copy())
        policy.trace[-1]=(out[:4].copy(),None,policy.trace[-1][2])
        print('Approach under bar',tick,round(1000*shift,1),'mm',self.mode,flush=True)
        return out

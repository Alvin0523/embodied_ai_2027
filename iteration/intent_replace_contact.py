"""Use an expert hand-camera goal as a second independent contact observation.

The live controller uses the existing visual lock, measured FK and the current
right camera. A workspace distance controls docking. After braking it is a
safety envelope, not an additional precision target for the arm.
"""
from collections import deque
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from intent_replace import CAM,Proposal,ROLES,state,tensor
from intent_replace_cache import S
from frontier_replace_retry import Retry,original,LEAVE,WORK,Z

OUT=Path('out/recheck/intent-contact')


def fit_workspace():
    radii=[]
    for path in sorted(S.glob('[0-9][0-9][0-9].npz')):
        with np.load(path) as z:
            if not bool(z['dev']):
                radii.append(np.linalg.norm(z['tip'][-1,:2]-WORK))
    assert len(radii)==686
    # Use only the inner decile of expert body-to-contact residuals,
    # and preserve the existing outer stop-and-realign boundary.
    bound=min(LEAVE,float(np.quantile(radii,.1)))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'workspace.json').write_text(json.dumps(dict(experts=len(radii),limit_m=bound,
           criterion='min(train p10 radial distance to WORK, existing leave radius)'))+'\n')
    return bound


class Contact(Proposal):
    def __init__(self):
        super().__init__()
        self.bound=json.loads((OUT/'workspace.json').read_text())['limit_m']
        assert 0.<self.bound<=LEAVE
        self.frames=deque(maxlen=3)

    @torch.inference_mode()
    def measure(self,gray,wrist):
        value=state(wrist)
        x=((torch.tensor(value,dtype=torch.float)[None]-self.center)/self.scale).clamp(-6,6)
        image=tensor(gray[None])
        pred,logits=zip(*(model(image,x,torch.tensor([2])) for model in self.models))
        return torch.cat(logits).softmax(1).numpy(),torch.cat(pred).numpy()

    def accept(self,s,wrist,gray,target_rotation):
        tray=np.array(s['tray'][:2])
        radius=float(np.linalg.norm(tray-WORK))
        tip=state(wrist)[:3]
        goal=np.r_[tray,Z-.21*target_rotation[2,0]]
        above=tip-goal
        wrist_error=wrist[:2,3]-(tray+.21*target_rotation[:2,0])
        # All inherited wrist, loading and motion constraints stay in force.
        allowed=(s['phase']=='descend' and s['parked'] and not any(s['velocity'])
                 and radius<=self.bound and np.linalg.norm(above[:2])<.028 and s['xy']<.028
                 and np.linalg.norm(wrist_error)<.033 and abs(s['z_error'])<.020
                 and s['angle']<.20 and abs(s['grip'])<.45)
        s['intent_votes']=0
        if not allowed or gray is None or np.ptp(gray)==0:
            self.frames.clear()
            return False
        prob,delta=self.measure(gray,wrist)
        error=above+delta
        # Each independently trained seed must select the replacement part,
        # and its goal must agree with both the hand and frozen head-camera lock.
        accepted=bool(np.all(prob.argmax(1)==ROLES.index('replacement'))
                      and all(np.all(np.linalg.norm(v[:,:2],axis=1)<.028)
                              and np.all(np.abs(v[:,2])<.020) for v in (delta,error)))
        s['intent']=dict(probabilities=prob.tolist(),delta=delta.tolist(),error=error.tolist(),
                         workspace_m=radius,limit_m=self.bound)
        if not accepted or any(np.array_equal(gray,seen) for seen in self.frames):
            self.frames.clear()
            return False
        self.frames.append(gray.copy())
        s['intent_votes']=len(self.frames)
        return len(self.frames)==3


class LearnedContact(Retry):
    def __init__(self,prefix):
        super().__init__(prefix)
        self.contact=Contact()
        self.preclose=deque(maxlen=3)
        self.intervention=None

    def predict(self,obs):
        # Keep the process-local record of the teacher request. It is only
        # exported at episode end. The policy receives no evaluation feedback.
        out=super().predict(obs)
        if self.t==len(self.prefix)+1100 and self.intervention is not None:
            if 'SLURM_ARRAY_JOB_ID' in os.environ:
                path=OUT/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
                np.savez_compressed(path/'request.npz',**self.intervention)
        return out

    def live(self,obs):
        # Do not let the parent accumulate a separate, image-blind close vote.
        self.votes=0
        out=super().live(obs)
        if self.goal is None or self.failed or self.close is not None:
            return out
        s=self.log[-1]
        wrist,base,_=original.measured(obs)
        axis=base.T@self.axis
        goal=original.yawrot(np.arctan2(axis[1],axis[0]))@original.FORM
        gray=None
        if s['phase']=='descend' and CAM in obs:
            gray=cv2.resize(cv2.cvtColor(obs[CAM],cv2.COLOR_RGB2GRAY),(128,96),
                            interpolation=cv2.INTER_AREA)
        if gray is None or 'joint_pos' not in obs or 'gripper_pos' not in obs:
            self.preclose.clear()
        else:
            self.preclose.append((self.t,gray.copy(),np.asarray(obs['joint_pos']).copy(),
                                  np.asarray(obs['gripper_pos']).copy(),self.cmd[-1][-1].copy(),
                                  out.copy(),np.asarray(s['tray']).copy()))
        if self.contact.accept(s,wrist,gray,goal):
            if len(self.preclose)==3:
                self.intervention={k:np.stack(col) for k,col in zip(
                    ('ticks','wrist_gray','joints','grip','previous','unforced','tray'),zip(*self.preclose))}
            self.close=self.t
            self.at_close=self.cmd[-1][-1].copy()
            self.base_height=float(wrist[2,3])
            self.loaded=0
            out=self.at_close.copy()
            out[15]=-1.
            out[16:]=0.
            if self.intervention is not None:
                self.intervention['issued']=out.copy()
            s['phase']='close'
        return out


if __name__=='__main__':
    # Reuse the original runner, replay validity checks and post-close meter.
    original.Probe=LearnedContact
    original.OUT=OUT
    if '--fit' in sys.argv:
        print(fit_workspace())
    else:
        original.run(int(os.environ['SLURM_ARRAY_TASK_ID']))


"""Single bounded intervention after an ordinary, observed C68 release approval.

The predictor and calibration are fitted on TRAIN. Runtime inputs are public
proprioception, head camera, measured wrists and the previous command. An
independent neighboring-tray match is required. Release still requires the
original live gate. No simulator state, score, scene id, or clock from reset.
"""
from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from g1_world_codec import observe
from rim_anchor import OtherTray
from tray_geometry import camera,rectify,plane,pixels
from carry_data import CAMS

FIT=Path('out/recheck/hybrid-sponge/drop/proposal.json')


class Nudge:
    def __init__(self,kind):
        if kind not in ('nudge','dwell'):raise ValueError(kind)
        fit=json.loads(FIT.read_text())
        assert fit['split']=='train' and fit['mode']==3 and fit['episodes']==365
        self.W=np.array(fit['W'])
        self.bias=np.array(fit['bias'])
        assert self.W.shape==(11,3) and self.bias.shape==(2,)
        self.kind=kind
        self.other=OtherTray()
        self.window=deque(maxlen=3)
        self.events=[]
        self.previous=None
        self.used=False
        self.active=False
        self.offset=None
        self.now=None

    def center(self,pos,rot,g):
        x=np.r_[1.,rot.T.ravel(),(g-1.59)*20.]
        return pos-.26*rot[:,0]+x@self.W

    def inspect(self,obs,t):
        self.now=t
        self.offset=None
        self.valid=False
        g=float(obs['gripper_pos'][1])
        rgb=obs[CAMS[0]]
        thumb=rgb[::8,::8]
        fresh=self.previous is None or not np.array_equal(self.previous,thumb)
        self.previous=thumb.copy()
        if not fresh or not 1.<g<1.66:
            self.window.clear()
            return
        q,p,r=obs['joint_pos'],obs['eef_pos'],obs['eef_quat']
        _,B=observe(q,p,r)
        c=camera(q)
        top=rectify(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),c)
        match=self.other.locate(top)
        if match is None or match[1]<=.54:
            self.window.clear()
            return
        uv=pixels(c,np.r_[match[0],.79])
        xy=plane(B@c,uv,.765)+self.bias
        rot=Rotation.from_quat(r[1]).as_matrix()*[1.,-1.,-1.]
        center=self.center(p[1],rot,g)
        self.record(t,xy,center,B)

    def record(self,t,xy,center,B):
        if not np.isfinite([*xy,*center]).all():
            self.window.clear()
            return
        if self.window and t!=self.window[-1][0]+4:self.window.clear()
        self.window.append((t,xy,center))
        if len(self.window)!=3:return
        s=np.stack([w[1]for w in self.window])
        self.target=np.median(s,axis=0)
        if np.max(np.linalg.norm(s-self.target,axis=1))>=.014:return
        self.pos=center
        self.B=B
        self.delta=self.target-center[:2]
        self.gap=float(np.linalg.norm(self.delta))
        self.valid=True

    def proposal(self):
        # Restrict the intervention to high, off-center releases and cap
        # translation below half of the predictor's p90 horizontal error.
        if not self.valid or not (.040<self.gap<.10 and .800<self.pos[2]<.87):return
        v=np.r_[self.delta,0.]
        move=(self.B[:3,:3].T@v)[:2]
        return move*min(.35,.016/max(1.e-9,np.linalg.norm(move)))

    def gate(self,allowed,dropped):
        t=self.now
        if not self.active:
            if self.used or not allowed or dropped:return allowed
            shift=self.proposal()
            if shift is None:return allowed
            self.used=self.active=True
            self.start=t
            self.origin=self.target.copy()
            self.initial=self.gap
            self.shift=shift if self.kind=='nudge' else shift*0.
            self.events.append(dict(tick=t,event='begin',kind=self.kind,gap=self.gap,
                     height=float(self.pos[2]),command=self.shift.tolist(),
                     candidate=shift.tolist(),target=self.origin.tolist()))
        elapsed=t-self.start
        consistent=(not dropped and self.valid and np.linalg.norm(self.origin-self.target)<.018
                    and self.gap<=self.initial+.016)
        if not consistent or elapsed>24:
            self.events.append(dict(tick=t,event='resume',reason='support' if not consistent else 'timeout'))
            self.active=False
            return False
        alpha=min(1.,(elapsed+4)/20.)
        self.offset=self.shift*(alpha*alpha*(3.-2.*alpha))
        if elapsed>=24:
            self.active=False
            self.events.append(dict(tick=t,event='release' if allowed else 'resume',
                                    reason='recheck',gap=self.gap,height=float(self.pos[2])))
            return allowed
        return False


def install(policy,variant='nudge'):
    """Install once on a fresh C68 policy before constructing Chain(policy)."""
    assert getattr(policy,'pack_mode',None)=='original'
    assert not hasattr(policy,'_drop_nudge') and policy.release_tick is None
    handler=Nudge(variant)
    policy._drop_nudge=handler
    original=policy.pack
    gate=policy.drop_gate
    check=gate.update

    def update(angle,wrist,entry):
        allowed=check(angle,wrist,entry)
        if handler.used and not handler.active:return allowed
        assert entry[0]==handler.now
        proposed=handler.gate(bool(allowed),gate.dropped)
        if not proposed and not handler.active and handler.used:
            # A later return to baseline requires a fresh release sequence.
            gate.ready=0
        return proposed

    def pack(obs,raw,arm):
        if handler.used and not handler.active:return original(obs,raw,arm)
        t=4*len(policy.cmd)
        handler.inspect(obs,t)
        first=not handler.active
        out=original(obs,raw,arm)
        if handler.offset is None:return out
        if first:
            handler.prev=policy.cmd[-1][-1].clone()
            assert handler.prev[15]<0
        assert (policy.release_tick==t)==bool(out[0,15]>0)
        assert (not handler.active) or (out[:,15]<0).all()
        out=out.clone()
        out[:,7:14]=handler.prev[7:14]
        out[:,7:9]+=torch.as_tensor(handler.offset,dtype=out.dtype,device=out.device)
        out[:,16:]=0.
        return out

    gate.update=update
    policy.pack=pack
    return handler

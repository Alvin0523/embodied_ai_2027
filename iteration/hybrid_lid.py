"""Optional causal lid permit for the guarded opening policy.

Use install(policy) after build_policy. It preserves the original MoreViews
gate and supplies additional positive evidence from the frozen RGB ensemble
only after the original opening controller reports a transfer. This module
does not read any scorer, scene identity, joint trajectory or command.
"""
from collections import deque
from pathlib import Path
import hashlib
import numpy as np
import torch
from night_lid_net import Latch,crop,reduce

MODELS=Path('out/recheck/night-lid-data/models')
ARCH=('appearance','temporal')
PANEL='3eedcaed31974b672e6b4f50453956c7ae6bea48e95154f26f74a1d1e643b6d0'
WEIGHTS={'appearance':'91482d9cb6a52894e8ff8fcce7b2720790173b24b3f5d3c9857dafaab56cee0a','temporal':'4d9bc4bc1deb8845bbe030203d2532582efa8c958b08222a9a6c29b8186f81cd'}
def load():
    duo=[]
    for name in ARCH:
        path=MODELS/(name+'.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHTS[name]:
            raise ValueError('unexpected camera checkpoint')
        z=torch.load(path,weights_only=True,map_location='cpu')
        if z['arch']!=name or z['train']!=360 or z['panel']!=PANEL:
            raise ValueError('unexpected camera training source')
        m=Latch(name)
        m.load_state_dict(z['weights'])
        duo.append(m.eval())
    return duo

def criterion(recent,base,original):
    # Frozen archival setting from night_lid_grade. Do not use elapsed time.
    return bool(len(recent)==28 and all(lo>.985 and fresh and sim>.54 for lo,fresh,sim in recent)
                and original>.48 and base.quiet>=16 and base.settled_now())

class Supplemental:
    def __init__(self,policy,models=None):
        self.parent=policy
        self.base=policy.guard
        self.models=load() if models is None else models
        self.images=deque(maxlen=13)
        self.recent=deque(maxlen=28)
        self.events=[]
        self.samples=[]

    def __getattr__(self,key):
        return getattr(self.base,key)

    @torch.inference_mode()
    def update(self,rgb):
        score,normal=self.base.update(rgb)
        if normal or getattr(self.parent,'authorized',False):
            self.images.clear()
            self.recent.clear()
            return score,normal
        self.images.append(reduce(torch.from_numpy(crop(rgb))[None])[0])
        x=torch.stack([self.images[-1],self.images[0]])[None]
        probs=[float(m(x).sigmoid()[0]) for m in self.models]
        original=float(self.base.audit[-1][0])
        self.recent.append((min(probs),self.base.repeat==0,score))
        proposed=criterion(self.recent,self.base,original)
        allowed=bool(proposed and self.parent.transfer is not None)
        self.samples.append([*probs,score,original,self.base.delta,self.base.quiet,
                             self.base.repeat,int(self.base.settled_now()),int(proposed),int(allowed)])
        if allowed:
            # Same latch and reset criteria as the underlying historical guard.
            self.base.enabled=True
            self.events.append(dict(sample=len(self.base.log)-1,probabilities=probs,
                                    similarity=score,quiet=self.base.quiet))
        return score,allowed

def install(policy):
    if isinstance(policy.guard,Supplemental):
        raise ValueError('duplicate supplemental guard')
    if policy.guard.min_quiet!=10 or policy.guard.min_mean!=.76:
        raise ValueError('unexpected visual thresholds')
    policy.guard=Supplemental(policy)
    return policy.guard


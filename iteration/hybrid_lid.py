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
from lid_guard import visual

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

class FocusedLid:
    """Check the central lid region when the wider scene is a weak match."""
    def __init__(self,prototypes):
        self.bank=self.crop(prototypes)
        self.history=deque(maxlen=36)

    @staticmethod
    def crop(x):
        # visual() flattens a 42 by 38 window. Remove lateral surroundings
        # and normalize the remaining columns independently of the floor.
        part=x.reshape(*x.shape[:-1],42,38)[...,9:29].reshape(*x.shape[:-1],-1)
        z=part-part.mean(axis=-1,keepdims=True)
        return z/np.maximum(1.e-7,np.linalg.norm(z,axis=-1,keepdims=True))

    def observe(self,vector,score,recent,base,original):
        center=float((self.bank@self.crop(vector)).max())
        self.history.append((center,score))
        if (len(self.history)<36 or len(recent)<20 or base.repeat!=0 or base.quiet<12
                or not original>.64 or not base.settled_now()):
            return False
        if not all(fresh and np.isfinite(lo) and lo>.985 for lo,fresh,_ in list(recent)[-20:]):
            return False
        values=np.asarray(self.history)
        return bool(np.isfinite(values).all() and np.isfinite(original)
                    and values.min()>.69 and values[:,0].mean()>.80 and values[:,1].mean()<.76)


class Supplemental:
    def __init__(self,policy,models=None):
        self.parent=policy
        self.base=policy.guard
        self.models=load() if models is None else models
        self.images=deque(maxlen=13)
        self.recent=deque(maxlen=28)
        self.events=[]
        self.samples=[]
        self.focus=None
        self.focus_events=[]

    def enable_focus(self):
        if self.focus is not None:
            raise ValueError('duplicate center camera check')
        self.focus=FocusedLid(self.base.prototypes)

    def __getattr__(self,key):
        return getattr(self.base,key)

    @torch.inference_mode()
    def update(self,rgb):
        score,normal=self.base.update(rgb)
        if normal or getattr(self.parent,'authorized',False):
            self.images.clear()
            self.recent.clear()
            if self.focus is not None:self.focus.history.clear()
            return score,normal
        self.images.append(reduce(torch.from_numpy(crop(rgb))[None])[0])
        x=torch.stack([self.images[-1],self.images[0]])[None]
        probs=[float(m(x).sigmoid()[0]) for m in self.models]
        original=float(self.base.audit[-1][0])
        self.recent.append((min(probs),self.base.repeat==0,score))
        proposed=criterion(self.recent,self.base,original)
        extra=False
        if self.focus is not None:
            extra=self.focus.observe(visual(rgb),score,self.recent,self.base,original)
        allowed=bool((proposed or extra) and self.parent.transfer is not None)
        if allowed and extra and not proposed:
            means=np.mean(self.focus.history,axis=0)
            self.focus_events.append(dict(sample=len(self.base.log)-1,center=float(means[0]),
                                          full=float(means[1]),quiet=self.base.quiet,
                                          confidence=min(p for p,_,_ in list(self.recent)[-20:])))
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


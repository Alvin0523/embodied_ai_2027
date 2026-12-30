"""Conservative alternate witness for a weak original lid template.

Use install(policy) INSTEAD OF hybrid_lid.install. The original and
first-generation learned gates remain authoritative. Additional evidence
only addresses first authorization and a continuing strong visual witness.
No score, elapsed time, scene identifier, robot or simulator state.
"""
from collections import deque
import numpy as np
import torch
from hybrid_lid import Supplemental, criterion, crop, reduce
from settled_lid import motion


class Corroboration:
    """Recompute motion from real patches even when the baseline resets."""
    def __init__(self):
        self.recent=deque(maxlen=28)
        self.last=deque(maxlen=16)

    def step(self,probabilities,extra,original,fresh,delta):
        # Secondary-bank corroboration, independently of the original
        # prototype. The latter must still be finite and weakly positive.
        ok=bool(fresh and np.isfinite([*probabilities,extra,original,delta]).all()
                and all(.998<p<=1. for p in probabilities)
                and .56<extra<=1.001 and .35<original<=1.001 and 0<=delta<=1)
        self.recent.append(ok)
        self.last.append(delta)
        return bool(len(self.recent)==28 and all(self.recent) and max(self.last)<.08
                    and max(list(self.last)[-4:])<.065)


class Strong(Supplemental):
    def __init__(self,policy,models=None):
        super().__init__(policy,models)
        self.extra=Corroboration()
        self.witness=False

    @torch.inference_mode()
    def update(self,rgb):
        score,normal=self.base.update(rgb)
        authorized=getattr(self.parent,'authorized',False)
        if normal or (authorized and not self.witness):
            self.images.clear()
            self.recent.clear()
            self.extra=Corroboration()
            self.witness=False
            return score,normal
        self.images.append(reduce(torch.from_numpy(crop(rgb))[None])[0])
        x=torch.stack([self.images[-1],self.images[0]])[None]
        probs=[float(m(x).sigmoid()[0]) for m in self.models]
        original,extra=map(float,self.base.audit[-1][:2])
        fresh=self.base.repeat==0
        self.recent.append((min(probs),fresh,score))
        ordinary=criterion(self.recent,self.base,original)
        delta=motion(self.base.patches) if len(self.base.patches)==21 else 1.
        strong=self.extra.step(probs,extra,original,fresh,delta)
        proposed=ordinary or strong
        allowed=bool(proposed and self.parent.transfer is not None)
        self.samples.append([*probs,score,original,self.base.delta,self.base.quiet,
                             self.base.repeat,int(self.base.settled_now()),int(proposed),int(allowed)])
        self.witness=allowed and not ordinary
        if allowed:
            # Only the historical branch may set its existing latch. If the
            # independent evidence weakens, it must re-enter via a normal gate.
            if ordinary:self.base.enabled=True
            if not authorized:
                self.events.append(dict(sample=len(self.base.log)-1,probabilities=probs,
                    similarity=score,quiet=self.base.quiet,independent=not ordinary,
                    secondary=extra,original=original,motion=delta))
        return score,allowed


def install(policy):
    if isinstance(policy.guard,Supplemental):
        raise ValueError('duplicate lid supplement')
    if policy.guard.min_quiet!=10 or policy.guard.min_mean!=.76:
        raise ValueError('unexpected visual thresholds')
    policy.guard=Strong(policy)
    return policy.guard

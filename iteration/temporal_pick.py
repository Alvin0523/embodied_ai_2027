"""Fuse overlapping predictions, always for the same execution tick, within one skill."""
import numpy as np
from collections import deque

class Ensemble:
    def __init__(self):
        self.history=deque(maxlen=4)

    def __call__(self,action):
        assert action.shape==(16,20)
        self.history.append(action.copy())
        chunks=[p[4*i:4*(i+1)] for i,p in enumerate(reversed(self.history))]
        # As in ACT, modestly favor older predictions. Preserve the current gripper decision.
        a=np.stack(chunks[::-1])
        weights=np.exp(-.04*np.arange(len(a)))
        for j in (3,10):
            q=a[...,j:j+4]
            q*=np.where((q*q[-1]).sum(-1,keepdims=True)<0,-1,1)
        merged=np.average(a,0,weights=weights)
        for j in (3,10):
            q=merged[...,j:j+4]
            q/=np.linalg.norm(q,axis=-1,keepdims=True)
        merged[:,14:16]=action[:4,14:16]
        out=action.copy()
        out[:4]=merged
        return out

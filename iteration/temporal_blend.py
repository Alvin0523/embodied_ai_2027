"""Combine overlapping absolute commands for the same future tick."""
import numpy as np

def blend(history, stride, decay):
    latest=history[-1]
    if decay is None:return latest.copy()
    blocks=np.stack([a[i*stride:(i+1)*stride] for i,a in enumerate(reversed(history))])
    for start in (3,10):
        q=blocks[:,:,start:start+4]
        q*=np.where((q*q[:1]).sum(-1,keepdims=True)<0,-1.,1.)
    weights=np.exp(-decay*np.arange(len(history)))
    out=latest.copy()
    out[:stride]=np.average(blocks,axis=0,weights=weights)
    for start in (3,10):
        q=out[:stride,start:start+4]
        q/=np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-8)
    out[:stride,14:16]=latest[:stride,14:16]
    assert np.isfinite(out).all()
    return out

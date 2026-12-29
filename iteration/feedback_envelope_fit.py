"""Recompute wrist tracking distances from the training split of the placement demonstrations."""
import numpy as np

def envelope():
    import torch
    torch.set_num_threads(1)
    db=torch.load('out/recheck/frontier-late/geometry-windows.pt',
                  map_location='cpu',mmap=True,weights_only=True)
    train=[]
    for r in db:
        if r['dev'] or r['ep']==159:continue
        i,j,v=r['i'],r['j'],r['v']
        x=r['x'][i-v-1:j-v].numpy()
        p=int(np.argmax(x[:,3]))
        assert 0<p<len(x)-1 and np.isfinite(x).all()
        train.append(x[p:])
    assert len(train)==685
    limits=[]
    for x in train:
        # Height is relative to the initial grip. Use only descent samples
        # with a loaded hand and positive downward tracking lag.
        z=x[(x[:,2]>.012)&(x[:,2]<.060)&(x[:,0]>1.30)&(x[:,0]<1.665)&(x[:,7]>.010)]
        if not len(z):continue
        # Euclidean tip tracking error and the corresponding signed z component.
        lateral=np.sqrt(np.maximum(0.,z[:,6]**2-z[:,7]**2))
        limits.append([np.max(lateral),np.max(z[:,7]),np.percentile(z[:,7],90)])
    assert len(limits)==453
    # Equal episode weights, including for long pauses.
    return np.percentile(np.stack(limits),75,axis=0)


if __name__=='__main__':
    from hybrid_install import TRACKING_ENVELOPE
    actual=envelope()
    np.testing.assert_allclose(actual,TRACKING_ENVELOPE,atol=1.e-7,rtol=0.)
    print('Tracking envelope from 453/685 loaded approaches in mm',np.round(1000*actual,3))

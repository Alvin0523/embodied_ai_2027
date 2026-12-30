"""Optional TRAIN-only sample plan and matched regularizer for a 24-row fit.

The entire on-disk artifact passed to this code is an array of raw cache row
IDs. Only the two deterministic calls in slots 20 and 22 change. No metadata
or geometry is given to the actor. No optimizer or model state changes here.
"""
from pathlib import Path
import numpy as np,torch,hashlib,json
D=Path('out/recheck/generalist-render/warpstudy-reach-v1')

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def paired_plan(samples,episode,seed,which='recovery',*,sweeps=2):
    """Return a copy of the original plan, a per-step loss mask, and an audit.

    samples is the CPU or GPU tensor from matched(ds, spec, device). Both
    comparison runs use the exact same output of this function. Slots 0–11
    are protected. Use the current opening-bank-v2 concatenation exclusively.
    """
    assert isinstance(samples,torch.Tensor) and samples.ndim==2 and samples.shape[1]==24
    assert samples.dtype==torch.int64 and sweeps in (1,2,3)
    d=samples.device
    v=samples.detach().cpu().numpy();ep=episode.detach().cpu().numpy()
    assert len(np.unique(ep))==802
    packed=D/'smooth_rows.npz'
    filehash=hashlib.sha256(packed.read_bytes()).hexdigest()
    assert filehash=='643551f777b87397972088d6a7509d8c099c303ebdcaa210f005e7727d10a0c5'
    assert hashlib.sha256((D/'smooth.json').read_bytes()).hexdigest()=='b955efcf0727a8757a0d7dd87a1e17a5511a7ec32685b84d137f8c52a4d55f28'
    info=json.loads((D/'smooth.json').read_text())
    assert info['sha256']==filehash and info['episode_hash']==digest(ep)
    with np.load(packed,allow_pickle=False)as x:rows=x[which]
    assert len(rows)*sweeps<=len(v) and len(rows)>0 and (ep[rows[:,0]]!=ep[rows[:,1]]).all()
    rng=np.random.default_rng(seed+33891)
    out=v.copy()
    gate=np.zeros(len(v),dtype='?')
    used=[]
    slots=np.array([20,22])
    keep=np.delete(v,slots,axis=1)
    for sweep in range(sweeps):
        # A disjoint, evenly distributed subset of original steps per pass.
        pool=np.arange(sweep,len(v),sweeps)
        pool=rng.permutation(pool)
        for j in rng.permutation(len(rows)):
            pp=rows[j,::1 if rng.integers(2) else -1]
            ok=(~gate[pool])&(~np.isin(ep[keep[pool]],ep[pp]).any(1))
            pos=np.flatnonzero(ok)
            if not len(pos):raise ValueError('Could not find disjoint placement')
            t=int(pool[pos[0]])
            gate[t]=True;out[t,slots]=pp;used.append([t,int(j)])
    assert gate.sum()==len(rows)*sweeps
    assert np.array_equal(np.delete(out,slots,axis=1),keep) and np.array_equal(v[~gate],out[~gate])
    assert np.array_equal(v[:,:12],out[:,:12])
    assert len(np.unique(ep[out]))==802
    stats=dict(steps=len(v),changed_steps=int(gate.sum()),proposed_rows=int(2*gate.sum()),
        actual_row_changes=int(np.count_nonzero(out-v)),plan_sha=digest(out),mask_sha=digest(gate),
        prior_sha=digest(v),placement_sha=digest(np.asarray(used)),retention_sha=digest(out[:,:12]),
        pool=which,seed=seed,sweeps=sweeps)
    return torch.from_numpy(out).to(d),torch.from_numpy(gate).to(d),stats

def regularizer(pred,z,gate,*,paired):
    """Matched loss for public/route flow training after pred = self.velocity(...).

    At zero flow time and zero noise the network predicts the normalized
    target itself. Two even slots are used. Base-local coordinates already
    express changes from each episode's own measured wrist origin. The
    paired-vs-independent comparison changes only the cross term.
    """
    assert pred.shape==z.shape==(24,16,24) and gate.ndim==0
    error=pred[20:24:2,:,:21].float()-z[20:24:2,:,:21].float()
    u,v=error.unbind(0)
    sq=(u.square()+v.square())*.5
    if paired:sq=sq-.5*u*v
    # Equivalently mix 50% individual loss with 50% finite-difference loss.
    score=sq[:,:6].mean(-1)+.65*sq[:,6:18].mean(-1)+1.2*sq[:,18:21].mean(-1)
    return (.65*score[:4].mean()+.35*score.mean())*gate.to(dtype=score.dtype)


class Comparison:
    """Training only. Retain the native target and compare the two predicted changes."""
    def velocity(self,d,v,t,st,emb):
        pred=super().velocity(d,v,t,st,emb)
        if self._capture:
            assert self._response is None
            self._response=pred
            if self._first:
                assert t[::2].count_nonzero()==0 and v[::2].count_nonzero()==0
                self._first=False
        return pred

    _response=None
    _first=True
    _capture=False
    def loss(self,d):
        assert self.spec['prior_noise']==0. and self.spec['frame']=='base'
        assert self.cue.training and self._response is None
        self._capture=True
        try:
            base,aux=super().loss(d)
            assert self._response is not None
            s=self.stats
            z=(self.representation(d['target'],d['context'],d['feedback'])-s['mu'])/s['sd']
            term=regularizer(self._response,z,d['compare_rows'],paired=self.spec['compare_changes'])
            return base+self.spec['regularizer']*term,aux
        finally:
            self._response=None
            self._capture=False

def row_plan(ds,batches,spec):
    ids,mask,receipts=paired_plan(batches,ds['episode'],spec['seed'],spec['data_pool'],sweeps=spec['sweeps'])
    assert torch.equal(ids[:,:12],batches[:,:12])
    raw=ids.cpu()
    ep=ds['episode'].cpu()[raw]
    ix=ds['ix'].cpu()[raw]
    selected=raw[mask.cpu()][:,[20,22]]
    assert len(ep.unique())==802 and torch.all(ds['episode'].cpu()[selected].diff(dim=1)!=0)
    assert torch.all(ds['ix'].cpu()[selected]%4==0)
    receipts['actual_draw']=digest(torch.stack([ep,ix],-1).numpy().astype('<i8'))
    receipts['coverage']=len(ds['episode'].cpu()[selected].unique())
    receipts['unique_rows']=len(selected.unique())
    return ids,mask,receipts

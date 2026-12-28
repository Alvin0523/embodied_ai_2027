"""Training-only dense trajectory targets for the learned GR00T conditioning path."""
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
from generalist_spatial_train import (sha,read,LABELS,observers,load,Expert as Original,attach as coarse)
from generalist_sync import Expert as Actor
SYNC=Path('out/recheck/generalist-render/sync-v15')
@lru_cache(maxsize=1)
def table():
    t=read(SYNC/'index.json')
    assert t['split']=='train' and t['count']==732 and t['measured']==732
    assert t['queries']==334615 and t['measured_queries']==334615
    return {r['episode']:r for r in t['records']}

def attach(ds,rows,pins):
    count=coarse(ds,rows,pins)
    n=len(ds['ix']);dev=ds['ix'].device
    ep=ds['episode'].cpu();idx=ds['ix'].cpu()
    delta=torch.zeros(n,16,6)
    valid=torch.zeros(n,16,dtype=torch.bool)
    seen=0
    for row in rows:
        i=int(row['episode'])
        if i not in table():continue
        rec=table()[i]
        path=SYNC/'train'/f'{i:03}.pt'
        assert sha(path)==rec['sha256'] and rec['action_hash']==row['action_hash']
        z=load(path)
        assert z['episode']==i and z['split']==row['split']=='train' and z['action_hash']==row['action_hash']
        assert z['measured'] and rec['measured'] and tuple(z['leads'])==tuple(range(1,17))
        pos,=torch.where(ep==i)
        ix=idx[pos]
        assert len(ix)==len(z['ix'])==rec['starts']
        src=torch.searchsorted(z['ix'],ix)
        assert torch.equal(z['ix'][src],ix)
        assert torch.allclose(ds['context'][pos.to(dev),:6].cpu(),z['origin'][src],rtol=1.e-6,atol=2.e-6)
        delta[pos]=z['delta'][src]
        valid[pos]=z['mask'][src]
        seen+=len(pos)
    assert 0<seen<=n and valid[:,:15].sum()==seen*15 and torch.isfinite(delta).all()
    ds['delta']=delta.to(dev)
    ds['delta_mask']=valid.to(dev)
    return count,seen

class Expert(Actor):
    def __init__(self,spec):
        super().__init__(spec)
        stat=load(LABELS/'stats.pt')
        for name in ('se2_mean','se2_std','interactive_mean','interactive_std'):
            s=stat[name].float()
            assert torch.isfinite(s).all()
            if name.endswith('_std'):assert s.min()>=.01999
            self.stats[name]=s.cuda()

        stat=load(SYNC/'stats.pt')
        for name in ('delta_mean','delta_std'):
            s=stat[name].float()
            assert torch.isfinite(s).all() and s.shape==(16,6)
            if name.endswith('_std'):assert s.min()>=.00099
            self.stats[name]=s.cuda()

    geometry_loss=Original.geometry_loss

    def loss(self,d):
        if self.cue.training:d=dict(d,feedback=self.jitter(d['feedback']))
        s=self.stats
        y=d['target']
        z=(self.representation(y,d['context'],d['feedback'])-s['mu'])/s['sd']
        b=len(z)
        emb=torch.full((b,),10,device=z.device,dtype=torch.long)
        noise=torch.randn_like(z)
        t=torch.rand(b,1,1,device=z.device)
        noise[::2]=0;t[::2]=0
        st,(future,base,interaction,trajectory)=self.embed(d,emb)
        pred=self.velocity(d,(1-t)*noise+t*z,t,st,emb)
        diff=(pred-(z-noise)).square()
        err=diff[:,:,:6].mean(-1)+.65*diff[:,:,6:18].mean(-1)+1.2*diff[:,:,18:21].mean(-1)+.85*diff[:,:,21:23].mean(-1)+.12*diff[:,:,23]
        # 0 is the measured-origin anchor. 0 through 3 are executed at each query.
        main=err.mean()+.5*err[::2,:4].mean()+.35*err[::2,0].mean()
        # At deterministic flow initialization the target velocity equals z.
        raw=pred[::2]*s['sd']+s['mu']
        p=self.coordinates(raw,d['context'][::2],d['feedback'][::2])
        target=y[::2]
        wrist=(p[:,:,:6]-target[:,:,:6])/s['s0']
        pose=F.smooth_l1_loss(wrist,torch.zeros_like(wrist),reduction='none')
        vel=(p[:,1:,:6]-p[:,:-1,:6]-(target[:,1:,:6]-target[:,:-1,:6]))/s['sdiff']
        speed=F.smooth_l1_loss(vel,torch.zeros_like(vel),reduction='none')
        path=pose[:,:4].mean()+.40*pose.mean()+.55*speed[:,:3].mean()+.25*speed.mean()
        # Fit the timing of signed changes from causal command feedback.
        # No classifier or threshold is used to emit an action.
        prior=-d['feedback'][::2,None,14:16]
        grip=target[:,:,21:23]
        switch=grip-torch.cat((prior,grip[:,:-1]),1)
        delta=p[:,:,21:23]-torch.cat((prior,p[:,:-1,21:23]),1)
        change=switch.abs()
        # Reset has no previous command and therefore no observed reversal.
        change[:,0]*=(d['feedback'][::2,3:7].square().sum(-1,keepdim=True)>0)
        boundary=F.smooth_l1_loss(delta,switch,reduction='none')*(1+change*1.5)
        boundary=boundary[:,:4].mean()+.35*boundary.mean()
        extra=F.smooth_l1_loss(future.float(),(d['future']-s['fm'])/s['fs'],reduction='none')
        extra=(extra.mean(-1)*d['valid']).sum()/d['valid'].sum().clamp_min(1)
        loss=main+self.spec['future']*extra+self.spec['path_loss']*path+self.spec['grip_loss']*boundary
        geo=self.geometry_loss(d,base,interaction)
        # Compare measured post-step motion in the single base frame of this
        # query, never a desired command against an instantaneous measurement.
        aim=(d['delta']-s['delta_mean'])/s['delta_std'].clamp_min(.0025)
        dense=F.smooth_l1_loss(trajectory.float(),aim,reduction='none').mean(-1)
        # Only verified measurements supervise this head. All examples still train actions.
        weight=d['delta_mask'].float()
        sync=(dense*weight).sum()/weight.sum().clamp_min(1)
        return loss+self.spec['scene_loss']*geo+self.spec['sync_loss']*sync,sync.detach()

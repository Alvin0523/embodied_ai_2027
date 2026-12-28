"""Measured training targets for the head and both wrist streams. No action correction."""
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
from generalist_spatial_train import (sha,read,LABELS,observers,load,Expert as Original,attach as coarse)
from generalist_support import Expert as Actor
SUPPORT=Path('out/recheck/generalist-render/bar-v12')
@lru_cache(maxsize=1)
def table():
    v=read(SUPPORT/'index.json')
    assert v['split']=='train' and v['count']==322 and v['queries']==157567
    assert len(set(v['episodes']))==len(v['records'])==322
    return {r['episode']:r for r in v['records']}

def attach(ds,rows,pins):
    seen=coarse(ds,rows,pins)
    n=len(ds['ix']);dev=ds['ix'].device
    ep=ds['episode'].cpu();idx=ds['ix'].cpu()
    value=torch.zeros(n,4,2,3)
    valid=torch.zeros(n,4,2,dtype=torch.bool)
    for row in rows:
        i=int(row['episode'])
        if i not in table():continue
        rec=table()[i]
        path=SUPPORT/'train'/f'{i:03}.pt'
        assert sha(path)==pins[str(path)] and rec['action_hash']==row['action_hash']
        z=load(path)
        assert z['episode']==i and z['split']==row['split']=='train' and z['action_hash']==row['action_hash']
        pos,=torch.where(ep==i)
        ix=idx[pos]
        assert len(ix)==len(z['ix'])==rec['starts']
        src=torch.searchsorted(z['ix'],ix)
        assert torch.equal(z['ix'][src],ix)
        for k,name in enumerate(('bar','pad','offset','offset')):
            value[pos,k]=z[name][src]
            valid[pos,k]=z[name+'_mask'][src]
        assert torch.equal(valid[pos,2],valid[pos,0]&valid[pos,1])
        diff=value[pos,1]-value[pos,0]-value[pos,2]
        if valid[pos,2].any():assert diff[valid[pos,2]].abs().max()<1.e-5
    assert torch.isfinite(value).all() and not value[~valid].count_nonzero()
    ds['support']=value.to(dev)
    ds['support_mask']=valid.to(dev)
    return seen

class Expert(Actor):
    def __init__(self,spec):
        super().__init__(spec)
        stat=load(LABELS/'stats.pt')
        for name in ('se2_mean','se2_std','interactive_mean','interactive_std'):
            s=stat[name].float()
            assert torch.isfinite(s).all()
            if name.endswith('_std'):assert s.min()>=.01999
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
        st,(future,base,interaction,metric)=self.embed(d,emb)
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
        # All three metric auxiliaries and the learned fusion compare
        # positions in the measured base axes. Their target masks are separate.
        valid=d['support_mask'].float()
        err=F.smooth_l1_loss(metric/.10,d['support']/.10,beta=.30,reduction='none').mean(-1)
        score=(err*valid).sum((0,2))/valid.sum((0,2)).clamp_min(1)
        pose=(score[0]+score[1]+.5*score[2]+score[3])/3.5
        return loss+self.spec['scene_loss']*geo+self.spec['contact_loss']*pose,pose.detach()

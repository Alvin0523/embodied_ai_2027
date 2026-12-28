"""Training-only supervision. The actor contains no reads of these label files."""
import hashlib,json
from pathlib import Path
import torch
from torch.nn import functional as F
from generalist_transport import Expert as Actor
from generalist_render_verify import training_parts
from generalist_trajectory_data import load
LABELS=Path('out/recheck/generalist-render/targets-v2')
SYNTH=Path('out/recheck/generalist-render/v2/95331')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())

def observers():
    # Separate camera-only auxiliary batch, deliberately excluding held-out
    # perturbations and the repeated original controls. Never action pairs.
    features=[];labels=[]
    for block,base in training_parts():
        features.append({k:block[k] for k in ('vl','image')})
        labels.append(base.float())
    out={k:torch.cat([a[k] for a in features]).cuda() for k in features[0]}
    out['base']=torch.cat(labels).cuda()
    assert out['base'].shape==(2048,3)
    return out

def attach(ds,rows,pins):
    # Labels are allocated only by this training entry, never by a validation
    # or live policy. Metadata is checked here and dropped after batch indexing.
    n=len(ds['ix'])
    device=ds['ix'].device
    ds['spatial']=torch.zeros(n,3,device=device)
    ds['interactive']=torch.zeros(n,3,30,device=device)
    ds['observed']=torch.zeros(n,3,dtype=torch.bool,device=device)
    ep=ds['episode'].cpu();idx=ds['ix'].cpu()
    ds['long']=torch.zeros(n,3,18,device=device)
    ds['long_mask']=torch.zeros(n,3,dtype=torch.bool,device=device)
    ds['identity']=torch.zeros(n,dtype=torch.long,device=device)
    ds['identity_mask']=torch.zeros(n,dtype=torch.bool,device=device)
    count=0
    for row in rows:
        i=int(row['episode']);path=LABELS/'train'/f'{i:03}.pt'
        assert row['split']=='train'
        if i!=1 and int(row['batch'])!=2:continue
        assert sha(path)==pins[str(path)]
        z=load(path)
        assert z['episode']==i and z['split']=='train' and row['action_hash']==z['action_hash']
        assert tuple(z['leads'])==(4,16,48) and tuple(z['interactive_leads'])==(0,48,112)
        hit,=torch.where(ep==i)
        ix=idx[hit];ids=hit.to(device)
        assert len(ix)>0 and z['interactive_mask'][ix,0].all()
        assert torch.equal(z['mask'][ix].bool(),ds['valid'][ids].cpu().bool())
        assert tuple(z['long_leads'])==(112,240,352)
        for key in ('long','long_mask','identity','identity_mask'):
            t=z[key][ix]
            assert torch.isfinite(t).all() and t.dtype==ds[key].dtype
            if key=='identity':assert (t>=0).all() and (t<=3).all()
            ds[key][ids]=t.to(device)
        for dst,src in [('spatial','se2'),('interactive','interactive'),('observed','interactive_mask'),('future','world')]:
            t=z[src][ix]
            assert torch.isfinite(t).all()
            ds[dst][ids]=t.to(device,dtype=ds[dst].dtype)
        count+=len(hit)
    assert int(ds['observed'][:,0].sum())==count
    return count

def reduced(loss,valid):
    return (loss*valid).sum()/valid.sum().clamp_min(1)

class Expert(Actor):
    def __init__(self,spec):
        super().__init__(spec)
        stat=load(LABELS/'stats.pt')
        count=stat['identity_count'].float()
        assert (count>0).all()
        weight=(count.sum()/count).sqrt()
        self.stats['identity_weight']=(weight/weight.mean()).cuda()
        for name in ('se2_mean','se2_std','interactive_mean','interactive_std','long_mean','long_std'):
            s=stat[name].float()
            assert torch.isfinite(s).all()
            if name.endswith('_std'):assert s.min()>=.01999
            self.stats[name]=s.cuda()

    def geometry_loss(self,d,base,interaction):
        s=self.stats
        now=base.float()*s['se2_std']+s['se2_mean']
        loc=F.smooth_l1_loss(now/.1,d['spatial']/.1,reduction='none').mean(1)
        loc=reduced(loc,d['observed'][:,0])
        o=d['aug']
        aux,_,_=self.cue.cameras(o['vl'],o['image'])
        pred=aux.float()*s['se2_std']+s['se2_mean']
        aug=F.smooth_l1_loss(pred/.1,o['base']/.1)
        goal=(d['interactive']-s['interactive_mean'])/s['interactive_std']
        err=F.smooth_l1_loss(interaction.float(),goal,reduction='none')
        # Both wrists participate throughout, regardless of stage. No grip
        # target or future state is ever passed to an action layer.
        pose=err[:,:,1:28].reshape(len(err),3,3,9)
        objects=pose[:,:,:,:3].mean((2,3))+.2*pose[:,:,:,3:].mean((2,3))
        world=reduced(objects+.6*err[:,:,0]+.35*err[:,:,28:].mean(2),d['observed'])
        return world+.45*loc+.25*aug

    def transport_loss(self,d,travel,identity):
        # Supervise signed motion and magnitude of both hands, manipulated
        # objects and mobile base in a common frame across transport horizons.
        s=self.stats
        z=(d['long']-s['long_mean'])/s['long_std']
        err=F.smooth_l1_loss(travel.float(),z,reduction='none')
        metric=travel.float()*s['long_std']+s['long_mean']
        # A smooth auxiliary direction penalty also applies as speeds approach
        # zero. All axes and horizons use the same scaling, with no sign gate.
        along=F.smooth_l1_loss(torch.tanh(metric/.1),torch.tanh(d['long']/.1),reduction='none')
        combined=(err+.5*along).reshape(len(z),3,6,3).mean(3)
        motion=reduced(combined[:,:,:3].mean(-1)+combined[:,:,3:].mean(-1),d['long_mask'])
        # Identities are offline labels only. No runtime state machine consumes them.
        idx=d['identity']
        loss=F.cross_entropy(identity.float(),idx,weight=s['identity_weight'],reduction='none')
        known=d['identity_mask']
        tagging=(loss*known).sum()/(known*s['identity_weight'][idx]).sum().clamp_min(1)
        return self.spec['long_loss']*motion+self.spec['identity_loss']*tagging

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
        # At deployment the previous continuous model command need not be
        # exactly +/-1. Perturb only that training input. The true signed
        # demonstration commands still supervise the current and next grip.
        obs=d['feedback']
        valid_prior=(obs[:,3:7].square().sum(1,keepdim=True)>0)
        err=torch.randn_like(obs[:,14:16])*self.spec['grip_sigma']
        measured=torch.cat([obs[:,:14],obs[:,14:16]+err*valid_prior,obs[:,16:]],1)
        st,(future,base,interaction,travel,identity)=self.embed(dict(d,feedback=measured),emb)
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
        # Two deterministic t=0 flow examples in slots 0 and 2 refer to the same
        # time at horizons 4:8 and 0:4. Both right grips are steady throughout
        # the past 12 and next 16 commands. There is no inference-time blending.
        overlap=F.smooth_l1_loss(p[0,4:8,22],p[1,:4,22],reduction='mean')*d['adjacent']
        loss=main+self.spec['future']*extra+self.spec['path_loss']*path+self.spec['grip_loss']*boundary
        geo=self.geometry_loss(d,base,interaction)
        route=self.transport_loss(d,travel,identity)
        return loss+self.spec['agreement']*overlap+self.spec['scene_loss']*geo+route,route.detach()

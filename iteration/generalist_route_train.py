"""Training-only supervision. The actor contains no reads of these label files."""
import hashlib,json
from pathlib import Path
import torch
from torch.nn import functional as F
from generalist_odopublic_train_data import attach_world,PATH
from generalist_route import Expert as Actor
from generalist_render_verify import training_parts
from generalist_trajectory_data import load
LABELS=Path('out/recheck/generalist-render/targets-v1')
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
        public=load(PATH/'stats.pt')
        assert public['n']==366173 and public['mean'].numel()==50
        self.stats['prior_probs']=torch.as_tensor(spec['learned_prior'],device='cuda',dtype=torch.float32)
        assert len(self.stats['prior_probs'])==12 and abs(float(self.stats['prior_probs'].sum())-1.)<1.e-5
        self.stats['om']=public['mean'].float().cuda()
        self.stats['os']=public['std'].float().cuda()
        stat=load(LABELS/'stats.pt')
        for name in ('se2_mean','se2_std','interactive_mean','interactive_std'):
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
        st,(future,base,interaction)=self.embed(d,emb)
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
        return loss+self.spec['agreement']*overlap+self.spec['scene_loss']*geo,geo.detach()

def training_routes(kind,rows):
    import numpy as np
    ids=sorted([int(r['episode']) for r in rows if r['split']=='train'])
    assert len(ids)==len(set(ids))==802
    joint=Path('out/recheck/generalist-audit/opening-modes-train-v18.npz')
    unsup=Path('out/recheck/generalist-render/plans-v19/labels.npz')
    assert sha(joint)=='9dcb39914b2f625d124c04281a200ed7135c3ba341b6a1079361ba5df45d5aa1'
    assert sha(unsup)=='088d657fa24ea6f723c1e9b719ae5c79aa99caf2b4ee6c909695470078941d18'
    with np.load(joint,allow_pickle=False) as a,np.load(unsup,allow_pickle=False) as b:
        assert ids==a['episode'].tolist()==b['episode'].tolist()
        assert np.bincount(a['mode']+1).tolist()==[1,101,483,102,115]
        labels={'joint':a['mode'],'cluster':b['k12'],'single':np.zeros(len(ids),np.int64)}[kind]
    counts=np.bincount(labels[labels>=0],minlength=12)
    assert counts.shape==(12,) and counts.sum()>=801
    prior=(counts/counts.sum()).tolist()
    index=torch.full((max(ids)+1,),-2,dtype=torch.long)
    index[ids]=torch.from_numpy(labels.copy())
    return index,prior

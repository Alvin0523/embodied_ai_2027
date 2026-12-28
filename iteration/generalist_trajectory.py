"""A single GR00T action expert trained on temporally aligned whole-body trajectories.

All action channels come from the native 16-step action decoder. Indexed time,
demonstration identity, sparse event labels and future trajectories are excluded
from policy inputs. Auxiliary supervision is restricted to training.
"""
from collections import deque
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from generalist_model import Expert as Native,Context,unpack
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from generalist_trajectory_codec import T,ST,absolute,encode,feedback,norm_for_horizon
from generalist_body import warp,unwarp
from ground_data import CAMS

class Expert(Native):
    def __init__(self,spec,*,weights=None):
        assert spec['history'] and spec['schema'] in ['increments-absolute6','deltaXYZ-absolute6']
        assert spec['source']=='native16'
        super().__init__(spec)
        self.increments=spec['schema']=='increments-absolute6'
        self.warp=spec['warp']
        assert self.h.config.add_pos_embed
        torch.manual_seed(spec['seed'])
        self.cue=Context(True)
        self.cue.s[0]=nn.Linear(WIDTH*(1+len(LAGS))+8,256)
        self.cue.cuda().eval()
        self.h.position_embedding.weight.requires_grad_(spec['positions'])
        if weights is None:
            # All global statistics are computed on the 802 training episodes.
            s=self.stats
            delta=unpack(ST.parent.parent/'displacement-stats.pt')
            for k in ['mu','sd']:s[k][:6].copy_(delta[k])
            timing=unpack(T/'stats.pt')
            assert timing['training']==802 and timing['leads']==(4,16,48)
            for k in ['fm','fs']:s[k]=timing[k].cuda()
            movement=unpack(ST)
            assert movement['windows']==165913
            for k in ['m0','s0','md','sdiff','pm','ps']:s[k]=movement[k].cuda()
            if self.warp:
                body=unpack(T/'body.pt')
                for k in ['mu','sd']:s[k][18:21].copy_(body[k])
            s['mu'],s['sd']=norm_for_horizon(s,self.increments)
        else:self.load(weights)

    def load(self,z):
        super().load(z)
        self.h.position_embedding.load_state_dict(z['positions'])

    def export(self):
        d=super().export()
        d['positions']={k:v.detach().cpu() for k,v in self.h.position_embedding.state_dict().items()}
        return d

    def embed(self,d,emb):
        s=self.stats
        x=(d['context']-s['hm'])/s['hs']
        st=d['state'].float()
        if self.spec['omit_passive']:
            x.reshape(len(x),1+len(LAGS),WIDTH)[:,:,24:64]=0
            st=st.clone()
            st[:,6:46]=0
        p=(feedback(d['context'],d['feedback'])-s['pm'])/s['ps']
        if not self.spec['use_prior']:p=torch.zeros_like(p)
        if self.cue.training:
            keep=torch.rand(len(x),2,device=x.device)
            measured=keep[:,0:1]>=self.spec['drop_state']
            x=x*measured
            st=st*measured
            p=p*measured*(keep[:,1:2]>=self.spec['drop_prior'])
        y,aux=self.cue(torch.cat((x,p),1),d['vl'],d['image'])
        return self.h.state_encoder(st[:,None],emb)+y,aux

    @torch.no_grad()
    def predict_raw(self,d):
        return super().predict(d)

    def coordinates(self,raw,x):
        d=absolute(raw,x,self.increments)
        if self.warp:
            d=torch.cat((d[:,:,:18],unwarp(d[:,:,18:21]),d[:,:,21:]),2)
        return d

    def representation(self,target,x):
        d=encode(target,x,self.increments)
        if self.warp:
            d=torch.cat((d[:,:,:18],warp(d[:,:,18:21]),d[:,:,21:]),2)
        return d

    @torch.no_grad()
    def predict(self,d):
        return self.coordinates(self.predict_raw(d),d['context'])

    def velocity(self,d,v,t,st,emb):
        h=self.h
        step=(t[:,0,0]*h.num_timestep_buckets).long()
        a=h.action_encoder(F.pad(v,(0,108)),step,emb)
        a=a+h.position_embedding(torch.arange(16,device=v.device))[None]
        args=dict(hidden_states=torch.cat([st,a],1),encoder_hidden_states=d['vl'].float(),timestep=step)
        if h.config.use_alternate_vl_dit:args.update(image_mask=d['image'],backbone_attention_mask=d['att'])
        return h.action_decoder(h.model(**args),emb)[:,-16:,:24].float()

    def loss(self,d):
        s=self.stats
        y=d['target']
        z=(self.representation(y,d['context'])-s['mu'])/s['sd']
        b=len(z)
        emb=torch.full((b,),10,device=z.device,dtype=torch.long)
        noise=torch.randn_like(z)
        t=torch.rand(b,1,1,device=z.device)
        noise[::2]=0;t[::2]=0
        st,future=self.embed(d,emb)
        pred=self.velocity(d,(1-t)*noise+t*z,t,st,emb)
        diff=(pred-(z-noise)).square()
        err=diff[:,:,:6].mean(-1)+.65*diff[:,:,6:18].mean(-1)+1.2*diff[:,:,18:21].mean(-1)+.85*diff[:,:,21:23].mean(-1)+.12*diff[:,:,23]
        # 0 is the measured-origin anchor. 0 through 3 are executed at each query.
        main=err.mean()+.5*err[::2,:4].mean()+.35*err[::2,0].mean()
        # At deterministic flow initialization the target velocity equals z.
        raw=pred[::2]*s['sd']+s['mu']
        p=self.coordinates(raw,d['context'][::2])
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
        return main+self.spec['future']*extra+self.spec['path_loss']*path+self.spec['grip_loss']*boundary,extra.detach()

class Model:
    def __init__(self,path,*,prefix=4):
        z=unpack(path)
        self.expert=Expert(z['spec'],weights=z)
        self.prefix=prefix
        assert prefix>0 and all(k%prefix==0 for k in LAGS)
        self.past=deque(maxlen=max(LAGS)//prefix+1)
        self.codes=[];self.raws=[];self.contexts=[];self.priors=[]

    @torch.inference_mode()
    def __call__(self,obs):
        q=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        previous=torch.as_tensor(obs['actions'],dtype=torch.float32).reshape(1,19)
        self.past.append(measure(q,previous[:,16:]))
        x=context(torch.stack([self.past[max(0,len(self.past)-1-lag//self.prefix)] for lag in (0,)+LAGS],1))
        d=self.expert.net.build({k:obs[k][None] for k in CAMS},q)
        d['context']=x.cuda()
        d['feedback']=previous.cuda()
        self.priors.append(previous[0].numpy().copy())
        raw=self.expert.predict_raw(d).cpu()
        code=self.expert.coordinates(raw,x)[0]
        self.raws.append(raw[0].numpy().copy())
        self.codes.append(code.numpy().copy())
        self.contexts.append(x[0].numpy().copy())
        return decode(code).numpy()

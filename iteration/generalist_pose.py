"""One native GR00T generalist learning rotations and time-indexed wrist displacements.
The measured pose and previous accepted pose are observations. Wrist orientation
is expressed in the selected input frame consistently at every query. All
coordinates are reconstructed before conversion to the 20-D command schema.
"""
from collections import deque
import torch
from torch import nn
from torch.nn import functional as F
from generalist_trajectory import Expert as Trajectory
from generalist_model import unpack
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from generalist_trajectory_codec import T
from generalist_pose_codec import encode,absolute,features,mat,quat
from ground_data import CAMS

class Expert(Trajectory):
    def __init__(self,spec,*,weights=None):
        assert spec['schema']=='increments-local6' and spec['warp'] and spec['use_prior']
        parent=dict(spec,schema='increments-absolute6')
        super().__init__(parent)
        self.spec=spec
        self.shift_pos=spec['prior_pos']
        self.shift_rot=spec['prior_rot']
        torch.manual_seed(spec['seed'])
        self.cue.s[0]=nn.Linear(WIDTH*(1+len(LAGS))+20,256).cuda()
        self.cue.eval()
        if weights is not None:self.load(weights)
        else:
            norms=unpack(T/'poses.pt')
            assert norms['n']==165913
            for k in ['pm','ps']:self.stats[k]=norms[k].cuda()
            for k,tag in [('mu','m'),('sd','s')]:
                a=norms[('cmd' if self.shift_pos else 'meas')+tag]
                b=norms[('cmd' if self.shift_rot else 'meas')+tag]
                self.stats[k][:,:6].copy_(a[:,:6])
                self.stats[k][:,6:18].copy_(b[:,6:18])

    @torch.amp.autocast('cuda',enabled=False)
    def coordinates(self,raw,x,prev):
        return absolute(raw,x,prev,self.shift_pos,self.shift_rot)

    @torch.amp.autocast('cuda',enabled=False)
    def representation(self,target,x,prev):
        return encode(target,x,prev,self.shift_pos,self.shift_rot)

    @torch.no_grad()
    def predict(self,d):
        return self.coordinates(self.predict_raw(d),d['context'],d['feedback'])

    def embed(self,d,emb):
        s=self.stats
        x=(d['context']-s['hm'])/s['hs']
        st=d['state'].float()
        if self.spec['omit_passive']:
            x.reshape(len(x),1+len(LAGS),WIDTH)[:,:,24:64]=0
            st=st.clone()
            st[:,6:46]=0
        with torch.amp.autocast('cuda',enabled=False):
            p=(features(d['context'],d['feedback'])-s['pm'])/s['ps']
        y,aux=self.cue(torch.cat([x,p],1),d['vl'],d['image'])
        return self.h.state_encoder(st[:,None],emb)+y,aux

    @torch.amp.autocast('cuda',enabled=False)
    def jitter(self,prev):
        # Training-only coherent perturbation of preceding commanded poses.
        # Targets are re-expressed around the perturbed reference. The physical
        # target commands and all current joint and image features stay fixed.
        assert self.cue.training
        prior=prev[:,:14].reshape(-1,2,7)
        active=(torch.rand(len(prior),1,1,device=prev.device)<self.spec['prior_noise'])
        active=active&(prior[...,3:].square().sum(-1,keepdim=True)>0)
        eps=torch.randn(len(prior),2,6,device=prev.device)
        orientation=mat(prior[...,3:])@mat(torch.cat((eps[...,3:]*.0175,torch.ones_like(eps[...,:1])),2))
        perturbed=torch.cat((prior[...,:3]+eps[...,:3]*.006,quat(orientation)),2)
        pose=torch.where(active,perturbed,prior)
        return torch.cat((pose.flatten(1),prev[:,14:]),1)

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
        st,future=self.embed(d,emb)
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
        code=self.expert.coordinates(raw,x,previous)[0]
        self.raws.append(raw[0].numpy().copy())
        self.codes.append(code.numpy().copy())
        self.contexts.append(x[0].numpy().copy())
        return decode(code).numpy()

"""Camera-specific learned metric cues with a measured wrist origin.

All returned commands are decoded from the native GR00T flow. Camera roles use
the public first-person / left / right image order. Each action chunk uses the
current measured wrist translations and a consistent rotation reference.
"""
from collections import deque
import torch
from torch import nn
from generalist_spatial import Expert as Spatial,SpatialContext
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from generalist_model import unpack
from generalist_trajectory_codec import T
from ground_data import CAMS

class VisualContext(SpatialContext):
    def __init__(self):
        super().__init__()
        def latent(n,out=6):
            return nn.Sequential(nn.Linear(n,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,out))
        self.bars=latent(16*64)
        self.fingers=latent(256)
        self.local=latent(16*64,3)
        self.fusion=latent(24,6)
        self.pose=latent(24,256)
    def forward(self,x,vl,image):
        b=len(x)
        # The 192 full-resolution native image tokens also enter GR00T.
        raw=vl[image.bool()].reshape(b,3,4,2,4,2,2048).float().mean((3,5))
        blocks=self.z(raw)
        fine=self.visual(blocks.flatten(1))
        base=self.location(fine)
        coarse=blocks.reshape(b,3,2,2,2,2,64).mean((3,5)).flatten(1)
        body=self.s(x)
        h=self.mix(torch.cat((body,coarse),1))
        fused=self.joint(torch.cat((h,fine),1))
        future=self.aux(fused)
        interaction=self.interaction(fused)
        intent=self.plan(torch.cat((base,interaction,future),1))
        # All quantities in this fusion are predictions made from public
        # observations. No measured scene coordinates are inputs.
        center=self.bars(blocks[:,0].flatten(1)).float()
        pads=self.fingers(body).float()
        gap=self.local(blocks[:,1:].flatten(2)).flatten(1).float()
        difference=pads-center
        weight=self.fusion(torch.cat([center,pads,difference,gap],1)).float().sigmoid()
        combined=torch.lerp(difference,gap,weight)
        joint=self.pose(torch.cat([center,pads,combined,gap],1))
        code=self.code(h+fused+intent+joint)
        metric=torch.stack((center,pads,gap,combined),1).reshape(b,4,2,3)
        return code[:,None],(future.reshape(-1,3,11),base,interaction.reshape(-1,3,30),metric)

class Expert(Spatial):
    def __init__(self,spec,*,weights=None):
        assert spec['prior_pos'] is False and spec['frame']=='base'
        # The fixed base axes are shared by all positions, hence normalization
        # for the rotation part can independently use either public reference.
        super().__init__(dict(spec,prior_rot=False))
        self.spec=spec
        self.shift_rot=spec['prior_rot']
        torch.manual_seed(spec['seed'])
        self.cue=VisualContext().cuda().eval()
        if weights is not None:self.load(weights)
        elif self.shift_rot:
            norms=unpack(T/'fixed-poses.pt')
            assert norms['n']==165913
            for k,m in [('mu','m'),('sd','s')]:
                self.stats[k][:,6:18].copy_(norms['cmd'+m][:,6:18])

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

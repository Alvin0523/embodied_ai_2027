"""A GR00T policy with an internal prediction of object and robot transport.

All inputs come from the public command and image history. There is one native
action decoder. The forecast and object probabilities are continuous model
features, never a branch or a command selection.
"""
from collections import deque
import torch
from torch import nn
from generalist_spatial import Expert as Spatial,SpatialContext
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from generalist_model import unpack
from ground_data import CAMS

class TransportContext(SpatialContext):
    def __init__(self):
        super().__init__()
        self.travel=nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,3*18))
        self.identity=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,4))
        self.intent=nn.Sequential(nn.Linear(3*18+4,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256))

    def forward(self,x,vl,image):
        base,fine,coarse=self.cameras(vl,image)
        body=self.s(x)
        h=self.mix(torch.cat((body,coarse),1))
        fused=self.joint(torch.cat((h,fine),1))
        future=self.aux(fused)
        interaction=self.interaction(fused)
        intent=self.plan(torch.cat((base,interaction,future),1))
        travel=self.travel(fused)
        identity=self.identity(fused)
        route=self.intent(torch.cat((travel,identity.softmax(1)),1))
        code=self.code(h+fused+intent+route)
        return code[:,None],(future.reshape(-1,3,11),base,interaction.reshape(-1,3,30),travel.reshape(-1,3,18),identity)

class Expert(Spatial):
    def __init__(self,spec,*,weights=None):
        super().__init__(spec)
        torch.manual_seed(spec['seed'])
        self.cue=TransportContext().cuda().eval()
        if weights is not None:self.load(weights)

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

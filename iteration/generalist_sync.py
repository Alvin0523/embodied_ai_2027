"""One learned GR00T decoder conditioned on a causal whole-body trajectory forecast.

All visual tokens are from the original public cameras. The two query groups are
trained jointly and emit no commands. The predicted wrist trajectory supplies
four contextual tokens for the GR00T flow. No teacher actions enter this model.
"""
from collections import deque
import torch
from torch import nn
from generalist_spatial import Expert as Spatial,SpatialContext
from generalist_data import measure,context,WIDTH,LAGS
from generalist_pose_codec import features
from generalist_codec import decode
from generalist_model import unpack
from ground_data import CAMS

class Grounding(SpatialContext):
    def __init__(self,separate):
        super().__init__()
        self.separate=separate
        self.tokens=nn.Parameter(torch.randn(1,48,64)*.035)
        self.queries=nn.Parameter(torch.randn(1,16,64)*.03)
        self.condition=nn.Linear(256,16*64)
        self.pool=nn.MultiheadAttention(64,4,batch_first=True)
        self.locate=nn.Sequential(nn.Linear(256+64,256),nn.LayerNorm(256),nn.SiLU())
        self.perceive=nn.Sequential(nn.Linear(256+64,256),nn.LayerNorm(256),nn.SiLU())
        self.sync=nn.Sequential(nn.Linear(256+256,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,16*6))
        self.guide=nn.Sequential(nn.Linear(24,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1536))
        self.horizon=nn.Parameter(torch.randn(1,4,1536)*.01)

    def forward(self,x,vl,image):
        b=len(vl)
        body=self.s(x)
        raw=vl[image.bool()].reshape(b,3,4,2,4,2,2048).float().mean((3,5))
        blocks=self.z(raw)
        fine=self.visual(blocks.flatten(1))
        coarse=blocks.reshape(b,3,2,2,2,2,64).mean((3,5)).flatten(1)
        h=self.mix(torch.cat((body,coarse),1))
        sources=blocks.reshape(b,48,64)+self.tokens
        queries=self.condition(body).reshape(b,16,64)+self.queries
        a=self.pool(queries,sources,sources,need_weights=False)[0]
        shared=a.mean(1)
        if self.separate:
            mobile=a[:,:8].mean(1)
            arms=a[:,8:].mean(1)
        else:mobile=arms=shared
        base_view=self.locate(torch.cat([fine,mobile],1))
        arm_view=self.perceive(torch.cat([fine,arms],1))
        base=self.location(fine)
        fused=self.joint(torch.cat((h,arm_view),1))
        future=self.aux(fused)
        interaction=self.interaction(fused)
        intent=self.plan(torch.cat((base,interaction,future),1))
        code=self.code(h+fused+intent)
        traj=self.sync(torch.cat((base_view,fused),1)).reshape(b,16,6)
        horizon=self.guide(traj.reshape(b,4,24))+self.horizon
        return (code[:,None],horizon),(future.reshape(-1,3,11),base,interaction.reshape(-1,3,30),traj)

class Expert(Spatial):
    def __init__(self,spec,*,weights=None):
        super().__init__(spec)
        torch.manual_seed(spec['seed'])
        self.cue=Grounding(spec['separate_queries']).cuda().eval()
        if weights is not None:self.load(weights)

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
        (y,horizon),aux=self.cue(torch.cat([x,p],1),d['vl'],d['image'])
        state=self.h.state_encoder(st[:,None],emb)+y
        return torch.cat([state,horizon.to(state.dtype)],1),aux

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

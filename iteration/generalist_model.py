"""One native GR00T action expert for the entire task.

Input motion comes from measured joints and the previous accepted base velocities.
No time, contact, scene, event, phase, external action proposal or demonstration is
supplied to the policy. The future-motion head has no downstream control path.
"""
from types import SimpleNamespace
from pathlib import Path
from collections import deque
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from generalist_data import D,J,WIDTH,LAGS,FUTURE,F_WIDTH,measure,context
from generalist_codec import decode
from ground_data import CAMS
from joint_features import Whole
from joint_model import setup

def unpack(path):
    return torch.load(path,map_location='cpu',weights_only=True)

class Context(nn.Module):
    def __init__(self,memory=True):
        super().__init__()
        self.memory=memory
        self.z=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,64),nn.SiLU())
        self.s=nn.Sequential(nn.Linear(WIDTH*(1+len(LAGS) if memory else 1),256),nn.LayerNorm(256),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(256+12*64,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.07),
                               nn.Linear(384,256),nn.SiLU())
        self.code=nn.Linear(256,1536)
        self.aux=nn.Linear(256,len(FUTURE)*F_WIDTH)
    def forward(self,x,vl,image):
        # Four pools per camera. The DiT also cross-attends to all original tokens.
        b=len(x)
        z=vl[image.bool()].reshape(b,3,2,4,2,4,2048).float().mean((3,5))
        token=self.z(z).flatten(1)
        encoder=self.s(x if self.memory else x[:,:WIDTH])
        h=self.mix(torch.cat([encoder,token],1))
        return self.code(h)[:,None],self.aux(h).reshape(b,len(FUTURE),F_WIDTH)

class Expert:
    def __init__(self,spec,*,weights=None):
        self.spec=spec
        self.net=Whole()
        self.h=self.net.h
        assert self.h.action_horizon==16
        self.h.num_inference_timesteps=spec['flow_steps']
        self.proj,self.block=setup(self.h,'lastblock' if spec['last'] else 'projection')
        self.cue=Context(spec['history']).cuda()
        if weights is not None:self.load(weights)
        else:
            self.stats={k:v.cuda() for k,v in unpack(D/'stats.pt').items() if torch.is_tensor(v)}
            if spec['source']=='pilot96':
                z=unpack(J.parent/'models/1-3000.pt')
                assert z['info']['mode']=='lastblock'
                with torch.no_grad():
                    for k,v in z['heads'].items():self.h.get_parameter(k)[10].copy_(v)
                    self.block.load_state_dict(z['block'])
                    # The old index 23 encoded a brake classifier. Learn the residual
                    # coordinate from scratch and do not issue conditional stops.
                    self.h.action_decoder.layer2.W[10,:,23].zero_()
                    self.h.action_decoder.layer2.b[10,23].zero_()
            else:assert spec['source']=='native16'
        self.h.eval()
        self.cue.eval()

    def load(self,z):
        with torch.no_grad():
            assert self.spec==z['spec']
            for name,v in z['projections'].items():self.h.get_parameter(name)[10].copy_(v)
            self.block.load_state_dict(z['block'])
            self.cue.load_state_dict(z['context'])
        self.stats={k:v.cuda() for k,v in z['stats'].items()}

    def export(self):
        return dict(projections={k:v[10].detach().cpu() for k,v in self.proj.items()},
                    stats={k:v.cpu() for k,v in self.stats.items()},spec=self.spec,
                    block={k:v.cpu() for k,v in self.block.state_dict().items()},
                    context={k:v.cpu() for k,v in self.cue.state_dict().items()})

    def embed(self,d,emb):
        st=self.h.state_encoder(d['state'][:,None].float(),emb)
        x=(d['context']-self.stats['hm'])/self.stats['hs']
        extra,pred=self.cue(x,d['vl'],d['image'])
        return st+extra,pred

    def loss(self,d):
        h=self.h
        s=self.stats
        z=(d['target']-s['mu'])/s['sd']
        b=len(z);emb=torch.full((b,),10,device=z.device,dtype=torch.long)
        noise=torch.randn_like(z);t=torch.rand(b,1,1,device=z.device)
        # Match deterministic inference start, alongside the continuous flow loss.
        noise[::3]=0;t[::3]=0
        v=F.pad((1-t)*noise+t*z,(0,108))
        step=(t[:,0,0]*h.num_timestep_buckets).long()
        a=h.action_encoder(v,step,emb)
        if h.config.add_pos_embed:a=a+h.position_embedding(torch.arange(16,device=z.device))[None]
        st,aux=self.embed(d,emb)
        args=dict(hidden_states=torch.cat([st,a],1),encoder_hidden_states=d['vl'].float(),timestep=step)
        if h.config.use_alternate_vl_dit:args.update(image_mask=d['image'],backbone_attention_mask=d['att'])
        vhat=h.action_decoder(h.model(**args),emb)[:,-16:,:24].float()
        diff=(vhat-(z-noise)).square()
        err=diff[:,:,:6].mean(-1)+.65*diff[:,:,6:18].mean(-1)+1.20*diff[:,:,18:21].mean(-1)+.8*diff[:,:,21:23].mean(-1)+.12*diff[:,:,23]
        main=err.mean()+.45*err[::3,:4].mean()
        extra=F.smooth_l1_loss(aux.float(),(d['future']-s['fm'])/s['fs'],reduction='none')
        extra=(extra.mean(-1)*d['valid']).sum()/d['valid'].sum().clamp_min(1)
        return main+self.spec['future']*extra,extra.detach()

    @torch.no_grad()
    def predict(self,d):
        h=self.h
        emb=torch.full((len(d['state']),),10,device='cuda',dtype=torch.long)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sf,_=self.embed(d,emb)
            y=h.get_action_with_features(d['vl'].float(),sf,emb,
                SimpleNamespace(backbone_attention_mask=d['att'],image_mask=d['image']),{},
                noise=torch.zeros(len(emb),16,132,device='cuda')).action_pred[:,:,:24].float()
        return y*self.stats['sd']+self.stats['mu']

class Model:
    """One complete inference call, including numerical conversion to the public action format."""
    def __init__(self,path,*,prefix=4):
        z=unpack(path)
        self.expert=Expert(z['spec'],weights=z)
        self.prefix=prefix
        assert prefix>0 and all(k%prefix==0 for k in LAGS)
        self.past=deque(maxlen=max(LAGS)//prefix+1)
        self.codes=[];self.contexts=[]
    @torch.inference_mode()
    def __call__(self,obs):
        raw=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        previous=torch.as_tensor(obs['actions'],dtype=torch.float32).reshape(1,19)
        self.past.append(measure(raw,previous[:,16:]))
        x=context(torch.stack([self.past[max(0,len(self.past)-1-lag//self.prefix)] for lag in (0,)+LAGS],1))
        d=self.expert.net.build({k:obs[k][None] for k in CAMS},raw)
        d['context']=x.cuda()
        code=self.expert.predict(d)[0].cpu()
        self.codes.append(code.numpy().copy())
        self.contexts.append(x[0].numpy().copy())
        return decode(code).numpy()


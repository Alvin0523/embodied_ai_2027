"""Whole-task GR00T with a choice of wrist coordinate representation.

The action expert predicts every command. Position displacements are measured
from this observation's own wrist positions. All rotations remain absolute.
No effect on recorded feedback, gripper signs or wheel coordinates.
"""
from collections import deque
import torch
from generalist_displacements import STATS,as_delta,as_absolute
from generalist_model import Expert as NativeExpert,unpack
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from ground_data import CAMS

class Expert(NativeExpert):
    def __init__(self,spec,*,weights=None):
        assert spec['schema'] in ('deltaXYZ-absolute6','absolute6')
        super().__init__(spec,weights=weights)
        self.delta=spec['schema']=='deltaXYZ-absolute6'
        if weights is None and self.delta:
            ref=unpack(STATS)
            assert ref['training']==165913 and ref['episodes']==802
            for k in ['mu','sd']:self.stats[k][:6].copy_(ref[k])

    def embed(self,d,emb):
        if not self.spec['omit_passive'] and not self.spec['drop_state']:
            return super().embed(d,emb)
        h=self.h
        x=(d['context']-self.stats['hm'])/self.stats['hs']
        st=d['state'].float()
        # Remove only the rolling contact-wheel coordinates at the input.
        # The driven wheel measurements and body motion remain available.
        if self.spec['omit_passive']:
            x.reshape(len(x),1+len(LAGS),WIDTH)[:,:,24:64]=0
            st=st.clone()
            st[:,6:46]=0
        if self.cue.training and self.spec['drop_state']:
            # Mask entire proprioception examples during training. Image
            # tokens still enter the cue and the native DiT via attention.
            keep=(torch.rand(len(st),1,device=st.device)>=self.spec['drop_state'])
            x=x*keep
            st=st*keep
        y,aux=self.cue(x,d['vl'],d['image'])
        return h.state_encoder(st[:,None],emb)+y,aux

    def loss(self,d):
        if self.delta:d=dict(d,target=as_delta(d['target'],d['context']))
        return super().loss(d)

    @torch.no_grad()
    def predict_raw(self,d):
        return super().predict(d)

    def coordinates(self,raw,obs):
        return as_absolute(raw,obs) if self.delta else raw

    @torch.no_grad()
    def predict(self,d):
        return self.coordinates(self.predict_raw(d),d['context'])

class Model:
    def __init__(self,path,*,prefix=4):
        z=unpack(path)
        self.expert=Expert(z['spec'],weights=z)
        self.prefix=prefix
        assert prefix>0 and all(k%prefix==0 for k in LAGS)
        self.past=deque(maxlen=max(LAGS)//prefix+1)
        self.codes=[];self.raws=[];self.contexts=[]

    @torch.inference_mode()
    def __call__(self,obs):
        q=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        previous=torch.as_tensor(obs['actions'],dtype=torch.float32).reshape(1,19)
        self.past.append(measure(q,previous[:,16:]))
        x=context(torch.stack([self.past[max(0,len(self.past)-1-lag//self.prefix)] for lag in (0,)+LAGS],1))
        d=self.expert.net.build({k:obs[k][None] for k in CAMS},q)
        d['context']=x.cuda()
        raw=self.expert.predict_raw(d).cpu()
        code=self.expert.coordinates(raw,x)[0]
        self.raws.append(raw[0].numpy().copy())
        self.codes.append(code.numpy().copy())
        self.contexts.append(x[0].numpy().copy())
        return decode(code).numpy()

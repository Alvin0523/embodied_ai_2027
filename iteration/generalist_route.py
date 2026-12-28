"""One camera-conditioned GR00T for the mobile base, both arms and both grippers.

Only public RGB, the task instruction, proprioceptive history, both world-frame tool readings and the preceding
accepted action are used. All additional quantities are network predictions.
The fitting-only label reader and objective are in generalist_spatial_train.
"""
from collections import deque
import torch
from torch import nn
from generalist_model import unpack,Context
from generalist_pose import Expert as Pose
from generalist_odopublic_codec import reading,history as world_history
from generalist_data import measure,context,WIDTH,LAGS
from generalist_codec import decode
from generalist_pose_codec import features
from generalist_spatial_codec import absolute,encode
from generalist_trajectory_codec import T
from ground_data import CAMS

def route_code(label):
    # Fixed-width code keeps the same learnable capacity across the ablation.
    assert label.ndim==1
    return (label[:,None]==torch.arange(12,device=label.device)[None]).float()

class SpatialContext(Context):
    def __init__(self):
        super().__init__(True)
        self.intent_latent=nn.Linear(12,256,bias=False)
        self.s[0]=nn.Linear(WIDTH*(1+len(LAGS))+20+50,256)
        self.visual=nn.Sequential(nn.Linear(3*4*4*64,384),nn.LayerNorm(384),nn.SiLU(),
                                  nn.Linear(384,256),nn.LayerNorm(256),nn.SiLU())
        self.location=nn.Linear(256,3)
        self.joint=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU())
        self.interaction=nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Linear(256,90))
        self.plan=nn.Sequential(nn.Linear(3+90+33,256),nn.LayerNorm(256),nn.SiLU(),
                                nn.Linear(256,256))
    def cameras(self,vl,image):
        # Preserve all three views and their spatial order. The unpooled
        # vision-language sequence is separately cross-attended by the DiT.
        raw=vl[image.bool()].reshape(len(vl),3,4,2,4,2,2048).float().mean((3,5))
        blocks=self.z(raw)
        fine=self.visual(blocks.flatten(1))
        base=self.location(fine)
        coarse=blocks.reshape(len(vl),3,2,2,2,2,64).mean((3,5)).flatten(1)
        return base,fine,coarse
    def forward(self,x,vl,image):
        base,fine,coarse=self.cameras(vl,image)
        body=self.s(x[:,:-12])+self.intent_latent(x[:,-12:])
        h=self.mix(torch.cat((body,coarse),1))
        fused=self.joint(torch.cat((h,fine),1))
        future=self.aux(fused)
        interaction=self.interaction(fused)
        intent=self.plan(torch.cat((base,interaction,future),1))
        code=self.code(h+fused+intent)
        return code[:,None],(future.reshape(-1,3,11),base,interaction.reshape(-1,3,30))

class Expert(Pose):
    def __init__(self,spec,*,weights=None):
        assert spec['frame'] in ('increments','base','wrist')
        assert spec['prior_pos']==spec['prior_rot']
        assert spec['schema']==spec['frame']+'-local6'
        super().__init__(dict(spec,schema='increments-local6'))
        self.spec=spec
        torch.manual_seed(spec['seed'])
        self.cue=SpatialContext().cuda().eval()
        self.fixed=spec['frame']!='increments'
        self.tool=spec['frame']=='wrist'
        if weights is not None:
            self.load(weights)
        elif self.fixed:
            norms=unpack(T/'fixed-poses.pt')
            assert norms['n']==165913
            tag=('cmd' if self.shift_pos else 'meas')+('_tool' if self.tool else '')
            for k,m in [('mu','m'),('sd','s')]:
                self.stats[k][:,:18].copy_(norms[tag+m])

    @torch.amp.autocast('cuda',enabled=False)
    def coordinates(self,raw,x,prev):
        if not self.fixed:return super().coordinates(raw,x,prev)
        return absolute(raw,x,prev,self.shift_pos,self.shift_rot,self.tool)
    @torch.amp.autocast('cuda',enabled=False)
    def representation(self,y,x,prev):
        if not self.fixed:return super().representation(y,x,prev)
        return encode(y,x,prev,self.shift_pos,self.shift_rot,self.tool)

    def embed(self,d,emb):
        s=self.stats
        x=(d['context']-s['hm'])/s['hs']
        st=d['state'].float()
        if self.spec['omit_passive']:
            x.reshape(len(x),1+len(LAGS),WIDTH)[:,:,24:64]=0
            st=st.clone();st[:,6:46]=0
        with torch.amp.autocast('cuda',enabled=False):
            p=(features(d['context'],d['feedback'])-s['pm'])/s['ps']
            w=(d['odometry']-s['om'])/s['os']
            # Missing EEF recordings and the matched control have zero contribution.
            # A live policy gets both sensors on every call.
            mask=d['has_odo'][:,None]
            w=torch.where(mask,w,0.) * float(self.spec['use_world'])
        # One categorical prior fitted to training demonstrations. Every query in
        # a rollout uses the same latent. Never look up an episode at inference.
        if self.cue.training:
            route=d['route']
        else:
            route=s['prior_probs'].argmax().expand(len(x))
        y,aux=self.cue(torch.cat([x,p,w,route_code(route)],1),d['vl'],d['image'])
        return self.h.state_encoder(st[:,None],emb)+y,aux
    def loss(self,d):
        raise RuntimeError('Use the fitting-only class for training')

class Model:
    def __init__(self,path,*,prefix=4):
        z=unpack(path)
        self.expert=Expert(z['spec'],weights=z)
        self.prefix=prefix
        assert prefix>0 and all(k%prefix==0 for k in LAGS)
        self.past=deque(maxlen=max(LAGS)//prefix+1)
        self.global_readings=deque(maxlen=max(LAGS)//prefix+1)
        self.world=[]
        self.codes=[];self.raws=[];self.contexts=[];self.priors=[]

    @torch.inference_mode()
    def __call__(self,obs):
        q=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        previous=torch.as_tensor(obs['actions'],dtype=torch.float32).reshape(1,19)
        p=torch.as_tensor(obs['eef_pos'],dtype=torch.float32).reshape(1,2,3)
        r=torch.as_tensor(obs['eef_quat'],dtype=torch.float32).reshape(1,2,4)
        self.global_readings.append(reading(q,p,r))
        z=self.global_readings
        body=world_history(torch.stack([z[max(0,len(z)-1-lag//self.prefix)] for lag in (0,)+LAGS],1))
        self.world.append(body[0].numpy().copy())
        self.past.append(measure(q,previous[:,16:]))
        x=context(torch.stack([self.past[max(0,len(self.past)-1-lag//self.prefix)] for lag in (0,)+LAGS],1))
        d=self.expert.net.build({k:obs[k][None] for k in CAMS},q)
        d['context']=x.cuda()
        d['odometry']=body.cuda()
        d['has_odo']=torch.ones(1,dtype=torch.bool,device='cuda')
        d['feedback']=previous.cuda()
        self.priors.append(previous[0].numpy().copy())
        raw=self.expert.predict_raw(d).cpu()
        code=self.expert.coordinates(raw,x,previous)[0]
        self.raws.append(raw[0].numpy().copy())
        self.codes.append(code.numpy().copy())
        self.contexts.append(x[0].numpy().copy())
        return decode(code).numpy()

"""Relative wrist controller and independent post-release interlock. Public sensors only."""
from finish_model import Finish,ROOT,normalized,cfg,torch
from finish_pack import compact,image,state as features
from ground_data import CAMS,np,cv2
from geometry import decode
from live_model import wheels
from pack_gate import Release

class Specialist:
    def __init__(self,pair,device='cuda'):
        assert pair in (1,3)
        self.device=device
        self.models=[]
        for i in (2*pair,2*pair+1):
            z=torch.load(ROOT/'models'/f'{i}.pt',map_location='cpu',weights_only=True)
            assert z['info']['config']==cfg(i) and cfg(i)['delta']
            net=Finish()
            net.load_state_dict(z['net'])
            self.models.append((net.to(device).eval(),z))
        self.allow_tick=self.close_tick=None
        self.enable_next=True
        self.ready=self.close=self.opened=0
        self.old=None
        self.log=[]
    @torch.inference_mode()
    def infer(self,obs,raw,prev):
        im=normalized(torch.from_numpy(np.stack([compact(image(obs[k])) for k in (CAMS[0],CAMS[2])]))[None].to(self.device))
        x=torch.cat([features(raw,prev),prev[:,14:16].sign()],1)
        preds=[]
        for net,z in self.models:
            p,h,v=net(im,((x-z['mx'])/z['sx']).clamp(-5,5).to(self.device))
            y=p[0,:,:21].cpu()*z['sy']+z['my']
            y[:,:18]+=x[:,18:36]
            preds.append((y,p[0,:,21:].cpu(),h[0,6:].sigmoid().cpu(),v.sigmoid().cpu()))
        y,flag,aux,view=[torch.stack(items) for items in zip(*preds)]
        return y.mean(0),flag.mean(0),float(aux[:,0].min()),float(aux[:,1].mean()),float(view.min())
    def descent(self,obs,raw,prev,y,prob,body,gate):
        if not gate.dropped and gate.lo[4]<=body[0,1]<=gate.hi[4]:
            local,flag,drop,_,_=self.infer(obs,raw,prev)
            for sl in (slice(3,6),slice(12,18)):
                y[:,sl]=torch.lerp(y[:,sl],local[:,sl],.68)
            prob=max(prob,drop,float((-flag[0,1]).sigmoid()))
        return prob
    def post(self,obs,raw,prev,t,released):
        y,flag,drop,grab,view=self.infer(obs,raw,prev)
        angle=float(obs['gripper_pos'][1])
        self.opened=self.opened+1 if angle<.6 else 0
        # A post-release view is weak evidence only. Require stable images, measured
        # opening and withdrawal before the next grasp is allowed.
        img=compact(image(obs[CAMS[0]]))[26:60,25:62].astype('f')
        delta=float(np.abs(img-self.old).mean()) if self.old is not None else 255.
        self.old=img
        ok=self.enable_next and t-released>=48 and self.opened>=6 and view>.92 and delta<6.
        if hasattr(self,'seat') and self.allow_tick is None:
            if hasattr(self.seat,'stable_frame'):
                self.seat.stable_frame=bool(self.opened>=12 and 0.<delta<6.)
            evidence=self.seat.update(obs[CAMS[0]],raw[0].numpy(),angle,t-released)
            ok=self.enable_next and self.opened>=12 and delta<6. and evidence
        self.ready=self.ready+1 if ok else 0
        if self.allow_tick is None and self.ready>=4:
            self.allow_tick=t
            print('Post-release visual permit',t,flush=True)
        if hasattr(self,'sponge') and self.allow_tick is not None:
            out=self.sponge.act(self,obs,raw,prev,t,y,flag)
            self.log.append([t,angle,drop,grab,view,delta,self.ready,1,int(self.close_tick is not None)])
            return out
        candidate=self.allow_tick is not None and (grab>.4 or float(flag[0,1])>0)
        self.close=self.close+1 if candidate else 0
        if self.close_tick is None and self.close>=2:
            self.close_tick=t
            print('Next grip command',t,flush=True)
        self.log.append([t,angle,drop,grab,view,delta,self.ready,int(self.allow_tick is not None),int(self.close_tick is not None)])
        hold=prev.repeat(16,1);hold[:,16:]=0.
        if self.opened<2 and self.close_tick is None:return hold
        # While still waiting, permit withdrawal only. No descent or base travel.
        if self.allow_tick is None and y[0,5]<prev[0,9]-.001:return hold
        if self.close_tick is not None and t-self.close_tick>=120:return hold
        vel=torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2.,2.)
        if self.allow_tick is None:vel.zero_()
        grip=torch.where(flag[:,:2]>0,-1.,1.)
        grip[:,1]=1. if self.close_tick is None else -1.
        return decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)

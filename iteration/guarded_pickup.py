"""Autonomous switch to the inside-part policy. Only observation history enters predict()."""
from opening_trial import OpeningTrial,torch,decode,wheels,odom,state,fk,CAMS,Inside,features
from inside_data import I
from contact_eval import Pickup
from lid_guard import Evidence
import numpy as np

class Guarded(OpeningTrial):
    average_transition=True
    def enable(self,mode,pickup,settled=False):
        self.spatial=None
        if mode.startswith(('fusion','left','motion','blend')):
            assert settled and pickup in ('retain1','retain3')
            assert mode.endswith('_w3')==(pickup=='retain3')
            mode=mode.removesuffix('_w3')
            from landing_policy import Spatial
            self.spatial=Spatial(int(mode[-1]),mode.startswith('left'),mode.startswith('motion'))
            if mode=='blend2':
                # Compare the full four-head mean in physical units before rotation normalization.
                extra=Spatial(2,True)
                self.spatial.variants+=extra.variants
                self.spatial.info+=extra.info
                assert len(self.spatial.variants)==4 and all(not z['config']['relative'] for z in self.spatial.info)
            mode='short'
        use_intent=mode in ('intent','retrieve','direct','calibrated')
        recalibrate=mode=='calibrated'
        if mode=='retrieve':
            from arrival import Arrival
            self.alignment=Arrival()
            mode='short'
        elif mode in ('direct','calibrated'):
            # Ablate only the approach template. The settled lid interlock remains mandatory.
            assert settled
            self.alignment=None
            mode='short'
        elif use_intent:mode='aligned'
        if mode=='peak':
            from contact_transition import PeakAligned
            self.alignment=PeakAligned()
            mode='short'
        elif mode=='aligned':
            from contact_transition import Aligned
            self.alignment=Aligned()
            mode='short'
        super().enable(mode)
        if recalibrate:
            from front_data import D
            self.z=torch.load(D/'calibrated.pt',map_location='cpu',weights_only=True)
            assert self.z['info']['calibration']=='motion-v1'
            self.net.load_state_dict(self.z['net'])
        from temporal_pick import Ensemble
        self.smooth=Ensemble() if pickup.startswith('smooth') else None
        self.retain=pickup.startswith(('retain','smooth'))
        if use_intent:
            from phase_open_fit import P
            from hand_intent import Intent
            self.spec=torch.load(P/'intent.pt',map_location='cpu',weights_only=True)
            assert self.spec['info']['future_steps']==[12,24,36]
            self.opener=Intent()
            self.opener.load_state_dict(self.spec['net'])
            self.opener.eval()
        if settled:
            from settled_lid import SettledEvidence
            self.guard=SettledEvidence()
        else:self.guard=Evidence()
        self.guard_log=[]
        self.pickup=pickup
        self.authorized=False
        self.wrist=None
        if pickup=='inside':
            self.data=torch.load(I/'inside.pt',map_location='cpu',weights_only=True)
            self.inside=Inside()
            self.inside.load_state_dict(self.data['net'])
            self.inside.eval()
        else:
            assert pickup in ('wrist1','wrist3','split1','split3','retain1','retain3','smooth1')
            self.wrist=Pickup(int(pickup[-1]),'alltrain')

    def whole(self,obs):
        raw=torch.tensor(obs['joint_pos']).float()[None]
        w=fk(raw)[:,0]
        d=self.m.build({c:obs[c][None] for c in CAMS},raw)
        a=torch.cat(self.cmd[:-1])
        body=state(odom(a),torch.tensor([len(a)]))
        arm=torch.cat([w[:,:,:3,3].flatten(1),w[:,:,:2,:3].flatten(1)],1)
        v=features(d['vl'],d['image'],self.proj).cpu()
        x=torch.cat([v,arm,body],1)
        p,f,c=self.inside(((x-self.data['mx'])/self.data['sx']).clamp(-5,5))
        y=p[0]*self.data['sy']+self.data['my']
        vel=torch.where(f[0,:,2:]>0,0.,y[:,18:21]).clamp(-2,2)
        closed=f[0,:,:2]>0
        closed[:,1]&=c[0].softmax(-1)[3]>.5
        grip=torch.where(closed,-1.,1.)
        return decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0).numpy()

    @torch.inference_mode()
    def predict(self,obs):
        if self.front_mode is None:return super().predict(obs)
        t=4*len(self.cmd)
        opening=self.spatial.step(self,obs) if self.spatial is not None else super().predict(obs)
        score,ready=self.guard.update(obs[CAMS[0]])
        permit=ready and self.transfer is not None
        if permit:
            self.authorized=True
            if self.wrist is None:
                out=self.whole(obs)
            else:
                out=self.wrist.predict(obs)
                if self.smooth is not None:out=self.smooth(out)
                if self.pickup.startswith('split'):
                    # Right hand alone transitions. The opener retains left arm and base.
                    out[:,:7]=opening[:,:7]
                    out[:,14]=opening[:,14]
                    out[:,16:]=opening[:,16:]
        else:
            if self.wrist is not None:self.wrist.observe(obs)
            out=opening
            if self.authorized:
                # Freeze the last commanded pose when the view changes. A pause
                # cannot initiate a new grasp, and should not release a carried part.
                if self.smooth is not None:self.smooth.history.clear()
                out=np.repeat(self.cmd[-2][-1:].numpy(),16,axis=0)
                if not self.retain:out[:,15]=1.
                out[:,16:]=0.
            if (out[:,15]<0).any():
                assert self.authorized and self.retain and self.cmd[-2][-1,15]<0
        assert out.shape==(16,20) and np.isfinite(out).all()
        self.guard_log.append((t,score,int(permit)))
        self.cmd[-1]=torch.from_numpy(out[:4].copy())
        self.trace[-1]=(out[:4].copy(),None,self.trace[-1][2])
        return out

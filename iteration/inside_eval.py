"""Use the coordinated approach, followed by the lid and inside-part expert.
Both choices of transition use model predictions. No labels or scripted trajectories at runtime.
"""
from inside_data import features,torch,I,state,odom
from inside_fit import Inside
from front_eval import FrontPolicy,decode,wheels
from approach_tracking import Tracking
class InsidePolicy(FrontPolicy):
    def enable(self,mode):
        assert mode in ('readiness','phase')
        super().enable('coordinated')
        self.switch=mode
        self.data=torch.load(I/'inside.pt',map_location='cpu',weights_only=True)
        self.inside=Inside()
        self.inside.load_state_dict(self.data['net']);self.inside.eval()
        self.phase_log=[]
    @torch.inference_mode()
    def action(self,d):
        if self.front_mode is None:return super().action(d)
        a=torch.cat(self.cmd) if self.cmd else torch.zeros(0,20)
        body=state(odom(a),torch.tensor([len(a)]))
        w=d['origin'][:,0].cpu()
        arm=torch.cat([w[:,:,:3,3].flatten(1),w[:,:,:2,:3].flatten(1)],1)
        v=features(d['vl'],d['image'],self.proj).cpu()
        x=torch.cat([v,arm,body],1)
        p,f,c=self.inside(((x-self.data['mx'])/self.data['sx']).clamp(-5,5))
        phase=c[0].softmax(-1)
        self.phase_log.append(phase.numpy().copy())
        if self.transfer is None:
            original=super().action(d)
            if self.transfer is None:
                if self.switch=='phase' and len(self.phase_log)>=3 and max(z[0] for z in self.phase_log[-3:])<.45:
                    self.transfer=len(a)
                    self.cmd.pop()
                else:return original
        else:
            # Maintain the same trace structure as the previous experiments.
            self.trace.append((None,None,arm[0,:6].reshape(2,3).numpy()))
        assert len(self.cmd)*4==len(a)
        y=p[0]*self.data['sy']+self.data['my']
        vel=torch.where(f[0,:,2:]>0,0.,y[:,18:21]).clamp(-2,2)
        closed=f[0,:,:2]>0
        # The gripper head and the image-conditioned stage estimate must agree.
        closed[:,1]&=phase[3]>.5
        grip=torch.where(closed,-1.,1.)
        out=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)
        assert out.shape==(16,20) and torch.isfinite(out).all()
        self.cmd.append(out[:4].clone())
        self.trace[-1]=(out[:4].numpy(),None,self.trace[-1][2])
        return out.numpy()

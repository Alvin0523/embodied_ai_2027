"""Compare the learned drive expert alone and with its matching arm outputs, from reset."""
from approach_tracking import Tracking
from front_data import D,visual,projection,torch,state,odom
from front_fit import Front,inputs
from geometry import decode,base
from live_model import wheels
import numpy as np
class FrontPolicy(Tracking):
    front_mode=None
    def enable(self,mode):
        assert mode in ('drive','coordinated','earlier')
        self.front_mode=mode
        self.proj=projection().cuda()
        self.z=torch.load(D/'front.pt',map_location='cpu',weights_only=True)
        self.net=Front()
        self.net.load_state_dict(self.z['net'])
        self.net.eval()
        self.cmd=[]; self.probs=[]; self.transfer=None
    @torch.inference_mode()
    def action(self,d):
        original=super().action(d)
        if self.front_mode is None:return original
        if self.transfer is not None:return original
        v=visual(d['vl'],d['image'],self.proj).cpu()
        arm=d['origin'][:,0,:,:3,3].flatten(1).cpu()
        a=torch.cat(self.cmd) if self.cmd else torch.zeros(0,20)
        body=state(odom(a),torch.tensor([len(a)]))
        x=inputs(v,arm,body)
        p,_,h=self.net(((x-self.z['mx'])/self.z['sx']).clamp(-5,5))
        self.probs.append(float(h.sigmoid()))
        if len(self.probs)>=3 and min(self.probs[-3:])>(.45 if self.front_mode=='earlier' else .65):
            self.transfer=len(a)
            return original
        y=(p[0]*self.z['sy']+self.z['my']).repeat_interleave(4,0)
        vel=y[:,18:21].clamp(-2,2)
        grip=torch.where(y[:,21:23]<0,-1.,1.)
        front=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6')
        torch.testing.assert_close(base(front),vel,atol=1e-5,rtol=1e-5)
        if self.front_mode=='drive':front[:,:16]=torch.from_numpy(original[:,:16])
        assert torch.isfinite(front).all() and front.shape==(16,20)
        self.cmd.append(front[:4].clone())
        self.trace[-1]=(front[:4].numpy(),*self.trace[-1][1:])
        return front.numpy()

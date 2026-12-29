"""Short corrective reach on a rejected closure, never changes grasp permissions."""
from collections import deque
import numpy as np
from intent_replace import Proposal,CAM
class Recenter:
    def __init__(self,wrist,model=None):
        self.wrist=wrist
        self.intent=Proposal() if model is None else model
        self.recent=deque(maxlen=3)
        self.active=0
        self.remaining=.018
        self.attempted=False
        self.calls=0
        self.events=[]
    def observe(self,obs):
        self.recent.clear()
        self.active=0
        return self.wrist.observe(obs)
    def predict(self,obs):
        self.calls+=1
        out=self.wrist.predict(obs)
        prev=np.asarray(obs['actions'])
        opened=prev[15]>0 and abs(float(obs['gripper_pos'][1]))<.45 and (out[:4,15]>0).all()
        parked=np.max(np.abs(prev[16:]))<.01 and np.max(np.abs(out[:4,16:]))<.01
        if self.attempted and not self.active:return out
        if not opened or not parked or CAM not in obs:
            self.recent.clear();self.active=0
            return out
        pred=self.intent(obs,'old')
        d=np.asarray(pred['delta_m'])
        im=obs[CAM][::6,::6,0]
        fresh=np.ptp(im)>0 and not any(np.array_equal(im,v) for _,v in self.recent)
        if not fresh or pred['probabilities'][0]<.90 or not .003<np.linalg.norm(d)<.034:
            self.recent.clear();self.active=0
            return out
        self.recent.append((d,im.copy()))
        # Entry requires a rejected request and three coherent observations.
        if len(self.recent)<3 or (not self.active and not self.wrist.log[-1][4]):return out
        median=np.median([delta for delta,_ in self.recent],axis=0)
        if np.linalg.norm(median-d)>.008 or median@d<=0:
            self.active=0
            return out
        if not self.attempted:
            self.attempted=True
            self.active=3
        # One brief micro-adjustment at most. Avoid diving into the support.
        command=.48*median
        command[2]=np.clip(command[2],-.003,.003)
        command*=min(1.,min(.007,self.remaining)/max(1e-8,np.linalg.norm(command)))
        changed=out.copy()
        changed[:4,7:10]=prev[None,7:10]+command[None]
        self.events.append(dict(call=self.calls,proposal=out[0,7:10].tolist(),previous=prev[7:10].tolist(),
                 delta=command.tolist(),p_old=pred['probabilities'][0],measured_delta=d.tolist()))
        self.active-=1
        self.remaining-=float(np.linalg.norm(command))
        assert self.remaining>=-1e-7 and (changed[:4,15]>0).all()
        assert np.array_equal(out[:,:7],changed[:,:7]) and np.array_equal(out[:,10:],changed[:,10:])
        return changed


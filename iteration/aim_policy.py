"""Visual wrist feedback with short movement history for the inside grasp."""
from aim_model import Aim,D,torch,config,images,np,state
from geometry import decode
from live_model import wheels
from ground_data import CAMS,cv2
from collections import deque
class Aimed:
    def __init__(self,pair,device='cuda'):
        self.device=device
        self.ensemble=[]
        self.history=deque(maxlen=3)
        self.log=[]
        for i in [pair*2,pair*2+1]:
            z=torch.load(D/f'{i}.pt',map_location='cpu',weights_only=True)
            assert z['info']['config']==config(i)
            net=Aim();net.load_state_dict(z['net'])
            self.ensemble.append((net.to(device).eval(),z))
        self.cfg=config(i)
    def observe(self,obs):
        self.history.append((cv2.resize(obs[CAMS[2]],(96,96),interpolation=cv2.INTER_AREA),np.asarray(obs['actions']).copy()))
    @torch.inference_mode()
    def eval_batch(self,x,pic):
        im=images(pic.to(self.device))
        y=[];flag=[];aux=[]
        for net,z in self.ensemble:
            o,u,h=net(im,((x-z['mx'])/z['sx']).clamp(-5,5).to(self.device))
            a=o[:,:,:21].cpu()*z['sy']+z['my']
            if self.cfg['relative']:a[:,:,:18]+=x[:,None,18:36]
            y.append(a);flag.append(o[:,:,21:].cpu());aux.append(torch.cat([u,h],1).cpu())
        return tuple(torch.stack(items).mean(0) for items in [y,flag,aux])
    @torch.inference_mode()
    def predict(self,obs):
        self.observe(obs)
        first,old=self.history[0];last,prev=self.history[-1]
        raw=torch.tensor(obs['joint_pos']).float()[None]
        x=state(raw,torch.tensor(prev[None]).float(),torch.tensor(old[None]).float())
        y,flag,aux=self.eval_batch(x,torch.from_numpy(np.stack([first,last]))[None])
        y,flag,aux=y[0],flag[0],aux[0]
        grip=torch.where(flag[:,:2]>0,-1.,1.)
        vel=torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2.,2.)
        self.last_aux=aux.numpy()
        self.log.append([float(flag[0,1].sigmoid()),float(aux[3].sigmoid()),float(aux[7].sigmoid()),*aux[:3].mul(.075).tolist(),*y[0,3:6].tolist()])
        return decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0).numpy()

class Focused:
    """Compare a visual veto on the old pickup with fully learned relative targeting."""
    def __init__(self,old,mode):
        assert mode in ('veto','relative','intent','combine')
        self.old=old;self.mode=mode
        self.aim=Aimed(3)
        self.local=Aimed(1) if mode in ('relative','combine') else None
        self.log=[]
    def observe(self,obs):
        self.aim.observe(obs)
        if self.local is not None:self.local.observe(obs)
        self.old.observe(obs)
    def predict(self,obs):
        old=self.old.predict(obs)
        goal=self.aim.predict(obs)
        if self.local is not None:local=self.local.predict(obs)
        if self.mode=='veto':out=old.copy()
        elif self.mode=='intent':out=goal.copy()
        else:out=local.copy()
        # Leave torso, base and left hand under the tested pickup model for the hybrid.
        if self.mode=='combine':
            out[:,:7]=old[:,:7];out[:,14]=old[:,14];out[:,16:]=old[:,16:]
        grip,view,near,*_=self.aim.log[-1]
        was_closed=bool(obs['actions'][15]<0)
        asked=bool((out[:4,15]<0).any())
        if not was_closed and not asked and hasattr(self,'feedback'):
            self.feedback.adjust(out,obs['actions'],self.aim.last_aux)
        if not was_closed and view<.50:out[:,15]=1.
        self.log.append([grip,view,near,int(was_closed),int(asked),int((out[:4,15]<0).any())])
        return out


class PickupCorrection:
    def __init__(self):
        with np.load(D/'feedback.npz') as z:self.coef=z['coef'];self.bound=z['bound']
        self.log=[]
    def adjust(self,out,prev,aux):
        # Use the frozen image and fused goal heads and short motion forecast.
        dx=out[3,7:10]-prev[7:10]
        x=np.stack((dx,.075*aux[:3],.075*aux[4:7],.045*aux[8:11]),axis=1)
        change=np.clip(np.sum(x*self.coef,axis=1),-self.bound,self.bound)
        out[:,7:10]+=np.minimum(np.arange(1,17)[:,None]/4,1.)*change
        self.log.append(change)

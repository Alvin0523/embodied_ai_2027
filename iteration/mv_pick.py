"""Live, three-view, short-horizon pickup. Only observations enter the model."""
from collections import deque
import cv2,numpy as np,torch
from mv_fit import D,MultiView
from geometry import decode
from live_model import wheels
from aim_data import state
from ground_data import CAMS
def command(y):
    value=y[:,:,:18]
    velocity=torch.where(y[:,:,23:24]>0,0.,y[:,:,18:21]).clamp(-2.,2.)
    grip=torch.where(y[:,:,21:23]>0,-1.,1.)
    return decode(torch.cat([value,grip,wheels(velocity)],dim=-1),None,'absolute6')
class MultiPickup:
    def __init__(self,paired,models=None,device='cuda'):
        self.buffer=deque(maxlen=3)
        self.models=[]
        self.device=device
        if models is not None:
            self.models=models
            return
        for i in range(int(paired)*2,int(paired)*2+2):
            ck=torch.load(D/'models'/f'{i}.pt',weights_only=True,map_location='cpu')
            assert ck['info']['k']==i and ck['info']['paired']==paired
            net=MultiView()
            net.load_state_dict(ck['net'])
            self.models.append(net.to(device).eval())
    def observe(self,obs):
        image=np.stack([cv2.resize(obs[k],(72,72),interpolation=cv2.INTER_AREA) for k in CAMS])
        self.buffer.append((image,np.asarray(obs['actions'],dtype='f').copy()))
    @torch.inference_mode()
    def predict(self,obs):
        self.observe(obs)
        earlier,older=self.buffer[0]
        current,prev=self.buffer[-1]
        im=torch.from_numpy(np.concatenate([earlier,current],axis=-1))[None].to(self.device)
        # Convert to the same measured-wrist and command history used by mv_pack.
        raw=torch.as_tensor(np.asarray(obs['joint_pos']),dtype=torch.float32)[None]
        x=state(raw,torch.from_numpy(prev)[None],torch.from_numpy(older)[None]).to(self.device)
        out=torch.stack([m.targets(m(im,x)[0],x) for m in self.models]).mean(0)
        cmd=command(out)[0].cpu().numpy()
        assert cmd.shape==(16,20) and np.isfinite(cmd).all()
        assert np.allclose(np.linalg.norm(cmd[:,[3,4,5,6,10,11,12,13]].reshape(-1,4),axis=1),1,atol=.001)
        return cmd
def pickup(mode):
    from aim_policy import Focused
    from contact_eval import Pickup
    assert mode in ('wrist','direct','paired')
    learner=Pickup(1,'alltrain') if mode=='wrist' else MultiPickup(mode=='paired')
    # All three variants must pass the same learned wrist-camera veto.
    return Focused(learner,'veto')


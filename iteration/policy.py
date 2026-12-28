"""Run the refitted native GR00T decoder on observed RGB, instruction and joint state."""
from pathlib import Path
from runtime_paths import root as runtime
import torch, numpy as np, sys
from eval_galbot import load,task
from geometry import decode, fk

@torch.no_grad()
def install(h,m):
    """Fold a trained affine map into the actual category-10 decoder weights."""
    # The paired ReLUs implement W x + b exactly since ReLU(x) - ReLU(-x) = x.
    assert m['mode'] in ('relative6','absolute6')
    w,b=m['w'],m['b']
    assert w.shape[1]==24 and b.shape==(24,)
    a=h.action_decoder.layer1
    z=h.action_decoder.layer2
    if m['layer']=='mlp':
        width=w.shape[0]
        a.W[10].zero_()
        a.b[10].zero_()
        a.W[10,:,:width].copy_(m['w1'])
        a.b[10,:width].copy_(m['b1'])
        z.W[10].zero_()
        z.b[10].zero_()
        z.W[10,:width,:24].copy_(w)
        z.b[10,:24].copy_(b)
    elif m['layer']=='first':
        a.W[10].zero_()
        a.b[10].zero_()
        a.W[10,:,:48].copy_(torch.cat([w,-w],1))
        a.b[10,:48].copy_(torch.cat([b,-b]))
        unit=torch.eye(24)
        z.W[10].zero_()
        z.b[10].zero_()
        z.W[10,:48,:24].copy_(torch.cat([unit,-unit]))
    elif m['layer']=='last':
        z.W[10,:,:24].copy_(w)
        z.b[10,:24].copy_(b)
    else: raise ValueError(m['layer'])
    h.num_inference_timesteps=1
    h.action_horizon=16
    h.config.action_horizon=16

class Policy:
    def __init__(self,weights,device):
        m=torch.load(weights,map_location='cpu',weights_only=True)
        self.device=device
        self.mode=m['mode']
        self.instruction=m.get('instruction',task)
        self.policy,self.pre,_=load(device)
        self.policy.config.use_bf16=False
        self.net=self.policy._groot_model
        install(self.net.action_head,m)
        self.zero=torch.zeros(1,16,132,device=device)

    @torch.inference_mode()
    def predict(self,obs):
        raw=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        batch={'task':[self.instruction],'observation.state':raw.clone()}
        for cam in ['first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb']:
            batch['observation.images.'+cam]=torch.tensor(obs[cam]).permute(2,0,1)[None]/255.
        packed=self.policy._filter_groot_inputs(self.pre(batch),include_action=False)
        assert packed['embodiment_id'].item()==10
        pred=self.net.get_action(packed,noise=self.zero).action_pred[:,:,:24]
        out=decode(pred.cpu(),fk(raw),self.mode)[0]
        assert out.shape==(16,20) and torch.isfinite(out).all()
        if (out[:,[3,4,5,6,10,11,12,13]].reshape(-1,4).norm(dim=-1)<.99).any():
            raise ValueError("Degenerate predicted orientation")
        return out.numpy()

def check(weights,device):
    import av
    from cache_views import frame,data
    from fit_decoder import predict
    p=Policy(weights,device)
    m=torch.load(weights,weights_only=True)
    errors=[]
    for ep,i in [(12,0),(12,3),(13,4)]:
        fn=f'{ep:02d}-{i}.pt'
        c=torch.load((runtime/'cache')/fn,weights_only=True)
        f=torch.load((runtime/'features')/fn,weights_only=True)
        obs={'joint_pos':c['raw'][0].numpy()}
        for cam in sorted((data/'videos').iterdir()):
            with av.open(str(cam/'chunk-000'/f'file-{ep:03d}.mp4')) as v:
                rgb=frame(v,c['t'])[0].permute(1,2,0)
                obs[cam.name.split('.')[-1]]=(rgb*255).round().byte().numpy()
        f['origin']=fk(c['raw'])
        expected=predict(m,f)[0].numpy()
        actual=p.predict(obs)
        diff=abs(expected-actual).max()
        print(fn,'largest deployment error',diff)
        errors.append(diff)
        assert diff<.005
    print("Reloaded native N1.7 policy passed",len(errors),"raw-observation checks.")
if __name__=='__main__':check(*sys.argv[1:])

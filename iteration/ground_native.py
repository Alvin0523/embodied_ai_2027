from ground_data import *
import torch
from eval_galbot import load as load_policy
from types import SimpleNamespace
from geometry import fk,encode,decode
instruction='Move to the chamber, open the lid with the arms, then grasp the part inside, lift it out and pack it in the box.'
class Native:
    def __init__(self):
        self.policy,self.pre,_=load_policy('cuda')
        self.policy.config.use_bf16=False
        self.net=self.policy._groot_model
        self.h=self.net.action_head
        self.h.action_horizon=16
        self.h.config.action_horizon=16
        self.h.num_inference_timesteps=4
        self.net.requires_grad_(False).eval()
    @torch.no_grad()
    def inputs(self,obs):
        raw=torch.tensor(obs['joint_pos']).float().reshape(1,77)
        b={'task':[instruction],'observation.state':raw.clone()}
        for c in CAMS:b['observation.images.'+c]=torch.tensor(obs[c]).permute(2,0,1)[None]/255.
        bi,ai=self.net.prepare_input(self.policy._filter_groot_inputs(self.pre(b),include_action=False))
        assert ai.embodiment_id.item()==10
        bo=self.net.backbone(bi)
        feat=self.h._encode_features(bo,ai)
        return dict(vl=feat.backbone_features,sf=feat.state_features,att=bo.backbone_attention_mask,image=bo.image_mask)
    def infer(self,d,state):
        n=len(state)
        return self.h.get_action_with_features(d['vl'],state,torch.full((n,),10,device='cuda',dtype=torch.long),
           SimpleNamespace(backbone_attention_mask=d['att'],image_mask=d['image']),{},
           noise=torch.zeros(n,16,132,device='cuda')).action_pred[:,:,:18]
def cache():
    idx=int(os.environ['SLURM_ARRAY_TASK_ID'])
    native=Native()
    from cache_views import frame
    import time
    order=ids('dev')[:8]+ids('train')[:96]
    for i in order[idx::4]:
        dest=ROOT/'native'/f'{i:03}.pt'
        if dest.exists():continue
        p=ROOT/'views'/f'{i:03}.npz'
        if not p.exists():continue
        data=np.load(p)
        src=Path(record(i)['path'])
        views={cam:av.open(str(next((src/'videos'/('observation.images.'+cam)).rglob('*.mp4')))) for cam in CAMS}
        items=[]
        sel=np.arange(0,len(data['ix']),3)
        state=data['state']
        try:
            for j in sel:
                t=int(data['ix'][j])
                obs={k:(frame(v,t)[0].permute(1,2,0)*255).round().byte().numpy() for k,v in views.items()}
                d=native.inputs(dict(**obs,joint_pos=state[j]))
                items.append({k:(v.bfloat16() if v.is_floating_point() else v).cpu() for k,v in d.items()})
        finally:
            for v in views.values():v.close()
        obj={k:torch.cat([d[k] for d in items]) for k in items[0]}
        obj['sel']=torch.tensor(sel)
        torch.save(obj,dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
        print('Cached',i,len(items),obj['vl'].shape,obj['sf'].shape,flush=True)
if __name__=='__main__':cache()

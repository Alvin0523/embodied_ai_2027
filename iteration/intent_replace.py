"""Causal demonstration goal proposal and offline audit of pilot wrist views.

No actions or scoring decisions are changed. The classifier receives the camera
only. The desired goal head combines camera, measured hand and task request.
"""
import json
import sys
import cv2
import numpy as np
import torch

from intent_replace_cache import O,CAM,images,Path,transform,arms
from intent_replace_train import state,Model,tensor,ROLES


class Proposal:
    def __init__(self,path=O/'goals.pt'):
        checkpoint=torch.load(path,weights_only=True,map_location='cpu')
        assert len(checkpoint['train_ids'])==686
        self.center=checkpoint['center']
        self.scale=checkpoint['scale']
        self.models=[]
        for params in checkpoint['models']:
            model=Model(True)
            model.load_state_dict(params)
            self.models.append(model.eval())

    @torch.inference_mode()
    def identify(self,gray):
        im=tensor(gray)
        p=torch.stack([m.identify(m.image(im)).softmax(1) for m in self.models])
        return p.mean(0).numpy()

    @torch.inference_mode()
    def __call__(self,obs,requested='replacement'):
        wrist=transform(obs['joint_pos'],arms[1])
        value=state(wrist)
        x=((torch.tensor(value,dtype=torch.float)[None]-self.center)/self.scale).clamp(-6,6)
        image=cv2.cvtColor(obs[CAM],cv2.COLOR_RGB2GRAY)
        small=cv2.resize(image,(128,96),interpolation=cv2.INTER_AREA)
        im=tensor(small[None])
        request=torch.tensor([ROLES.index(requested)])
        pred,logits=zip(*(model(im,x,request) for model in self.models))
        prob=torch.cat(logits).softmax(1).mean(0)
        change=torch.cat(pred).mean(0).numpy()
        return dict(request=requested,visual_class=ROLES[int(prob.argmax())],probabilities=prob.tolist(),
                    tip_target_in_base=(value[:3]+change).tolist(),delta_m=change.tolist())


def audit():
    model=Proposal()
    checks=[]
    for root,job in [('frontier-replace','93144'),('frontier-retry','93207')]:
        for f in sorted((O.parent/root/job).glob('*/summary.json')):
            run=f.parent
            summary=json.loads(f.read_text())
            rows=json.loads((run/'control.json').read_text())
            t=summary['close']
            if t is None:
                t=min(rows,key=lambda r:r['z_error'])['tick']
            checks.append((run,t,'replacement','close' if summary['close'] else 'lowest_wrist'))
    for num in [3,4]:
        run=O.parent/'phase-advance'/'92912'/str(num)
        s=json.loads((run/'summary.json').read_text())
        first=json.loads((Path(s['source'])/'summary.json').read_text())['grasp_tick']
        checks.extend([(run,first,'old','close'),(run,s['next_grip'],'sponge','close')])
    rows=[]
    for folder,t,expected,event in checks:
        ticks=t+np.arange(-40,1,4)
        gray=images(next(folder.rglob(CAM+'.mp4')),ticks,50)
        p=model.identify(gray)
        classes=[ROLES[j] for j in p.argmax(1)]
        result=dict(source=str(folder),event=event,tick=t,expected=expected,last=classes[-1],
                    camera_matches=sum(k==expected for k in classes),views=len(ticks),p=p.tolist())
        # Real prior traces omit raw robot joints in some trials. Do not
        # substitute prior commands for measured FK when estimating endpoints.
        if (folder/'robot.npz').exists():
            with np.load(folder/'robot.npz') as z:
                q=z['q'][t//4]
            out=model({CAM:np.repeat(gray[-1,:,:,None],3,axis=-1),'joint_pos':q},expected)
            assert np.allclose(out['probabilities'],p[-1],atol=1e-5)
            result['goal']=out
        rows.append(result)
        print(folder,expected,event,classes[-1],result['camera_matches'],len(ticks),p[-1].round(3))
    (O/'pilot-views.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    audit()


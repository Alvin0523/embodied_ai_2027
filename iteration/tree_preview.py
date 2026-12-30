"""Run the learned opening selector on GR00T features from live observations."""
from pathlib import Path
import sys
import torch
from skill_tree import Router
from benchmark import run
from geometry import fk
from policy import Policy
from runtime_paths import root

class OpeningPolicy(Policy):
    def __init__(self,dest):
        super().__init__(root/'final/decoder.pt','cuda')
        self.router=Router(torch.load(dest/'skills.pt',map_location='cpu',weights_only=True))
        self.net.action_head.action_decoder.layer1.register_forward_pre_hook(self.capture)
        self.counts=[0,0,0]

    def capture(self,layer,inputs):
        self.first=inputs[0][:,-16:].detach().float().cpu()

    @torch.inference_mode()
    def predict(self,obs):
        self.first=None
        super().predict(obs)
        assert self.first is not None and self.first.shape==(1,16,1024)
        origin=fk(torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77))
        output=self.router.tick(self.first,origin)[0]
        self.counts[self.router.choice]+=1
        assert output.shape==(16,20) and torch.isfinite(output).all()
        assert (output[:,[3,4,5,6,10,11,12,13]].reshape(-1,4).norm(dim=-1)>.99).all()
        return output.numpy()

if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve()
    model=OpeningPolicy(dest)
    run(model,dest/'preview',8,5000)
    print('Skill counts',model.counts)

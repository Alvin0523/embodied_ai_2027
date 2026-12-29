"""Optional experimental release. Preserve live grip, lid and subsequent sponge checks."""
import numpy as np
from carry_policy import Placement
from packing_variants import block,shift_xy
import torch
class TestedPlacement(Placement):
    def pack(self,obs,raw,arm):
        seq=getattr(self,'correction_blocks',None)
        if seq is not None:
            angle=float(obs['gripper_pos'][1])
            if not .85<=angle<=1.665:
                self.drop_gate.dropped=True
                self.correction_blocks=None
                return super().pack(obs,raw,arm)
            if len(seq):
                return seq.pop(0).repeat(4,1)
            self.release_tick=len(self.cmd)*4
            self.correction_blocks=None
            print('Adjusted release',self.release_tick,self.pack_mode,flush=True)
            return self.release_action
        out=super().pack(obs,raw,arm)
        if self.release_tick is None or self.pack_mode=='original':return out
        # The normal learned motion and all release checks have already passed.
        previous=self.cmd[-1][-1].cpu().numpy()
        if previous[15]>=0 or len(self.rim.log)<3:return out
        shift=shift_xy(self.rim.log,self.pack_mode)
        extra=block(previous,out[0].cpu().numpy(),shift)
        self.release_action=out.clone()
        self.release_action[:,7:9]+=torch.as_tensor(shift,dtype=out.dtype,device=out.device)
        self.release_action[:,16:]=0
        self.release_tick=None
        parts=torch.as_tensor(extra,dtype=out.dtype,device=out.device).reshape(6,4,20)
        self.correction_blocks=list(parts[1:])
        return parts[0].repeat(4,1)

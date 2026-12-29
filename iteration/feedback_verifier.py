"""Short-horizon, observation-only placement classifier. The network gets no scores or clock."""
import cv2
import numpy as np
import torch
from torch import nn
from pathlib import Path
from feedback_views import grasp_position,view

D=Path('out/recheck/dock/seating')
def gray(x):
    z=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    return cv2.resize(z,(48,48),interpolation=cv2.INTER_AREA)

def observation(ortho,hand):
    return np.stack((gray(ortho),gray(hand)))

class Verifier(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        channels=6 if kind=='fusion' else 3
        self.net=nn.Sequential(nn.Conv2d(channels,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
             nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
             nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
             nn.Conv2d(32,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.Flatten())
        self.out=nn.Sequential(nn.Linear(32*9,48),nn.SiLU(),nn.Dropout(.24),nn.Linear(48,1))
    def forward(self,x):
        z=(x.float()-165)/70
        if self.kind=='fusion':z=z.flatten(1,2)
        else:z=z[:,:,int(self.kind=='hand')]
        return self.out(self.net(z))[:,0]

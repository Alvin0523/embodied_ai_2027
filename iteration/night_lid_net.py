"""Two lightweight classifiers of a settled lid, trained from earlier public RGB.
Only completed rollout metadata supplies labels. The live network takes two images.
"""
import cv2, torch, numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from collections import deque

def crop(rgb):
    mini=cv2.resize(rgb,(96,72),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(mini,cv2.COLOR_RGB2GRAY)

def reduce(im):
    return F.avg_pool2d(im.float()[:,None],2,2)[:,0].round().to(torch.uint8)

class Latch(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.net=nn.Sequential(nn.Conv2d(2,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
                 nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
                 nn.Conv2d(24,36,3,2,1),nn.GroupNorm(6,36),nn.SiLU(),
                 nn.Flatten(),nn.Linear(36*5*6,64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,1))
    def forward(self,x):
        y=x.float()[:,:,:,:]
        if self.mode=='temporal':
            y=(y-125)/70.
        elif self.mode=='appearance':
            z=(y[:,:1]-y[:,:1].mean((2,3),keepdim=True))/y[:,:1].std((2,3),keepdim=True).clamp_min(18)
            y=torch.cat([z,z-F.avg_pool2d(z,5,1,2,count_include_pad=False)],1)
        else:raise ValueError(self.mode)
        return self.net(y)[:,0]


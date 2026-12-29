"""Condition an entire opening on the desired leading hand, without using rollout phase labels."""
import torch
from landing_model import Landing
class LeftFirst(Landing):
    def __init__(self,inject):
        super().__init__(inject)
        self.role=torch.nn.Linear(1,192,bias=False)
    def forward(self,images,x,points,role=None):
        b=len(x)
        z=self.rgb(images).reshape(b,3,-1)
        views=[fn(z[:,i]) for i,fn in enumerate(self.local)]
        landmarks=torch.cat([fn(h) for fn,h in zip(self.heads,views)],1)
        q=points if self.inject else torch.zeros_like(points)
        h=self.fuse(torch.cat(views+[self.lang(x[:,:384]),self.state(x[:,384:]),landmarks,q],1))
        if role is None:role=h.new_ones(b,1)
        h=h+self.role(role)
        route=self.plan(h)
        y=self.ctrl(torch.cat([h,route],1)).reshape(b,4,24)
        return y,route,landmarks

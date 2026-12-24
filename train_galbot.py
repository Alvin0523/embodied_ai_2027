"""Adapt mixed-resolution GalBot views for LeRobot's GR00T camera stack."""
import torch.nn.functional as F
from lerobot.policies.groot import processor_groot as processor

original = processor._to_uint8_bthwc

def square_view(*args, **kwargs):
    view = original(*args, **kwargs)
    b,t,h,w,c = view.shape
    if (h,w)==(224,224):
        return view
    scale=224/max(h,w)
    nh,nw=round(h*scale),round(w*scale)
    y,x=(224-nh)//2,(224-nw)//2
    frames=view.reshape(b*t,h,w,c).permute(0,3,1,2).float()
    frames=F.interpolate(frames,(nh,nw),mode="bilinear",align_corners=False,antialias=True)
    frames=F.pad(frames,(x,224-nw-x,y,224-nh-y))
    return frames.round().to(view.dtype).permute(0,2,3,1).reshape(b,t,224,224,c)

processor._to_uint8_bthwc=square_view

if __name__=="__main__":
    from lerobot.scripts.lerobot_train import main
    main()

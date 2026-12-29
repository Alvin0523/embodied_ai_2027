"""Post-release visual registration fallback. Does not change any motor command."""
from collections import deque
import cv2
import numpy as np
from tray_geometry import border,camera,rectify,screen,world,pixels,locate,transform,arms
from packing_continuity import ContinuousSeat
from rim_anchor import OtherTray
from night_chain_geometry import ring,desk

def rotated(top):
    """When the axis-aligned crop fails, look for exactly one oblique sponge."""
    line=border(top)
    if line is None:return None
    o,u,v=line
    xy=o+np.arange(-140,231)[None,:,None]*u+np.arange(130)[:,None,None]*v
    rect=cv2.remap(top,xy.astype('f'),None,cv2.INTER_LINEAR)
    red,g,b=rect.astype('f').transpose(2,0,1)
    m=((g>red+11)&(g>=b-7)&(g>140)&(red>115)).astype('uint8')
    n,lab,stats,centers=cv2.connectedComponentsWithStats(m)
    opts=[]
    for k1 in range(1,n):
        area=stats[k1][-1];x,y=centers[k1]
        if not (130<area<850 and 8<y<70):continue
        pts=np.stack(np.where(lab==k1)[::-1],1).astype('f')
        w,h=sorted(cv2.minAreaRect(pts)[1])
        if 7<w<34 and 15<h<50 and 1.2<h/w<3.0 and area/(w*h)>.60:
            opts.append((area,x-140,y,w,h))
    if len(opts)!=1:return None
    hint=opts[0][1]+49
    gray=rect.mean(2).astype('f')
    response=np.zeros(gray.shape[1])
    for k in (4,7,10):
        a=np.minimum(np.roll(gray,k,axis=1),np.roll(gray,-k,axis=1))-gray
        response+=np.clip(a[13:102],0,10).mean(0)/3
    idx=np.arange(len(response))-140
    select=(idx>-125)&(idx<145)&(np.abs(idx-hint)<29)
    if not np.any(select):return None
    best=int(np.argmax(np.where(select,response,0)));left=idx[best]
    if response[best]<2:return None
    center=o+u*(left+52)+v*62
    return world(center),float(np.arctan2(u[1],u[0])),float(response[best]),hint,left

def patch(rgb,c,rim):
    """Same projection plane, handle window and validity bounds as seat_check.crop."""
    pos,angle=rim[:2]
    h=np.arange(-63,64,dtype='f')/350.
    u=np.array([np.cos(angle),np.sin(angle)])
    v=np.array([-u[1],u[0]])
    xy=pos-h[:,None,None]*u-h[None,:,None]*v
    maps=pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.83)],axis=2))
    a=cv2.remap(rgb,maps.astype('f'),None,cv2.INTER_LINEAR)
    if np.mean(a[20:-20,20:-20].sum(2)==0)>.08:return None
    return a,pos,angle

class AngleSeat(ContinuousSeat):
    """Keep the original handle checks. Require corroborating support and lift."""
    def __init__(self):
        super().__init__()
        self.other=OtherTray()
        self.window=deque(maxlen=12)
        self.events=[]
        self.z0=None
        self.last=None

    def update(self,rgb,q,angle,elapsed):
        z=transform(q,arms[1])[2,3]
        if self.z0 is None:self.z0=z
        raw=rgb[::8,::8]
        fresh=self.last is None or not np.array_equal(raw,self.last)
        self.last=raw.copy()
        if self.lost or angle>.45 or elapsed<20 or not fresh:
            self.window.clear()
            return self.vote(None,angle,elapsed)
        rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        c=camera(q)
        top=rectify(rgb,c)
        direct=locate(top)
        fallback=direct is None or direct[3] is None or direct[2]<2.
        rim=rotated(top) if fallback else direct
        if rim is None:
            self.window.clear()
            return self.vote(None,angle,elapsed)
        pos=screen(rim[0])
        other=self.other.locate(top)
        support=other[1] if other is not None else 0.
        disagreement=np.linalg.norm(pos-screen(other[0])) if other else 999.
        corroborated=bool(support>.37 and disagreement<15.)
        if fallback and not corroborated:
            self.window.clear()
            return self.vote(None,angle,elapsed)
        image=patch(rgb,c,rim)
        texture=self.vote(image,angle,elapsed)
        if image is None or self.lost:
            self.window.clear()
            return False
        if self.window and elapsed!=self.window[-1][0]+4:self.window.clear()
        pt,edge=desk(top,pos,rim[1])
        point,r,conf=ring(rectify(rgb,c,.81),pos)
        dx,dy=point-pos
        self.window.append([elapsed,z-self.z0,edge,np.linalg.norm(pt-pos),support,disagreement,dx,dy,conf])
        _,rise,wall,wall_error,sim,gap,u,v,quality=np.median(self.window,axis=0)
        # A clear sidewall alone does not establish a seated disc. Reuse the
        # minimum radial support from the frozen DiscSeat texture check.
        edge_ok=bool(wall>.30 and wall_error<12 and quality>=.52)
        centered=bool(sim>.54 and gap<12 and abs(u)<=12 and abs(v)<=12 and quality>.54)
        ok=bool(texture and len(self.window)==12 and rise>.035 and (edge_ok or centered))
        self.events.append(dict(elapsed=elapsed,action='seat',fallback=fallback,rise=rise,
                           texture=texture,edge=edge_ok,centered=centered,accepted=ok,
                           right_support=wall,disagreement=gap,ring=[u,v,quality]))
        return ok

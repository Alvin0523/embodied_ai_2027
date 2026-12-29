"""Public head-camera rectified geometry near release, in the robot base frame."""
import numpy as np
import cv2
from tray_geometry import P,screen,world,camera,rectify,transform,arms

def circular_kernels():
    y,x=np.mgrid[-59:60,-59:60].astype('f')
    radius=np.hypot(x,y)
    kernels=[]
    for r in [43,46,49,52]:
        w=np.exp(-.5*((radius-r)/1.6)**2)
        w=(w/w.sum())/np.maximum(1,radius**2)
        kernels.append((r,w*x*x,w*y*y,2*w*x*y))
    return kernels

KERNELS=circular_kernels()

def ring(im,center):
    """Search near the kinematic proxy for radial gradients on a circular outline."""
    p=np.rint(center).astype(int)
    roi=cv2.getRectSubPix(im,(191,191),tuple(p.astype(float)))
    g=cv2.GaussianBlur(cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype('f'),(5,5),1.1)
    gx=cv2.Sobel(g,-1,1,0,scale=.125)
    gy=cv2.Sobel(g,-1,0,1,scale=.125)
    mag=np.hypot(gx,gy)
    norm=np.maximum(3.,mag)**2
    xx,yy,xy=gx*gx/norm,gy*gy/norm,gx*gy/norm
    ys,xs=np.mgrid[-36:37,-36:37].astype('f')
    def cc(x,k):return cv2.matchTemplate(x,k,cv2.TM_CCORR)
    maps=np.stack([cc(xx,u)+cc(yy,v)+cc(xy,w) for r,u,v,w in KERNELS])
    best=maps-.00005*(xs**2+ys**2)[None]
    ir,y,x=np.unravel_index(best.argmax(),best.shape)
    return p+np.array([x-36,y-36]),KERNELS[ir][0],float(maps[ir,y,x])

def desk(top,center,slope):
    """Fit the outer right edge of the packing box against the blue floor."""
    u=np.array([np.cos(slope),np.sin(slope)])
    v=np.array([u[1],-u[0]])
    yy,xx=np.mgrid[-48:44,20:112]
    grid=center+xx[...,None]*u+yy[...,None]*v
    r,g,b=cv2.remap(top,grid.astype('f'),None,cv2.INTER_LINEAR).astype('f').transpose(2,0,1)
    blue=(b>r+18)&(b>g+6)
    transition=blue[:,4:]&~blue[:,:-4]&(r[:,:-4]>145)
    response=cv2.GaussianBlur(transition.mean(0).astype('f')[:,None],(1,13),2.0)[:,0]
    i=int(response.argmax())
    return center+(i+22-61)*u,float(response[i])

from tray_geometry import locate,pixels
from packing_continuity import ContinuousSeat

class EdgeSeat(ContinuousSeat):
    """Correct the box crop against the right edge when the image supports it.

    Preserve the handle texture, arm separation, motion and temporal tests of
    ContinuousSeat. A rotated sponge can identify the box after the opening.
    """
    def __init__(self):
        super().__init__()
        self.evidence=[]
    def update(self,rgb,q,angle,elapsed):
        rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        c=camera(q)
        top=rectify(rgb,c)
        rim=locate(top,True)
        if rim is None or rim[3] is None or rim[2]<2.:
            return self.vote(None,angle,elapsed)
        center,slope=rim[:2]
        edge,confidence=desk(top,screen(center),slope)
        shift=np.linalg.norm(edge-screen(center))
        if confidence>.30 and shift<=32:
            center=world(edge)
        self.evidence.append([elapsed,confidence,shift,*center])
        h=np.arange(-63,64,dtype='f')/P
        u=np.array([np.cos(slope),np.sin(slope)])
        v=np.array([-u[1],u[0]])
        xy=center-h[:,None,None]*u-h[None,:,None]*v
        uv=pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.83)],axis=2))
        patch=cv2.remap(rgb,uv.astype('f'),None,cv2.INTER_LINEAR)
        if np.mean(patch[20:-20,20:-20].sum(2)==0)>.08:
            return self.vote(None,angle,elapsed)
        return self.vote((patch,center,slope),angle,elapsed)

from collections import deque

class DiscSeat(EdgeSeat):
    """Use stationary circular support after a measured open-hand withdrawal."""
    def __init__(self):
        super().__init__()
        self.discs=deque(maxlen=16)
        self.disc_log=[]
        self.cleared=False
        self.last_thumb=None
    def update(self,rgb,q,angle,elapsed):
        before=len(self.evidence)
        texture=super().update(rgb,q,angle,elapsed)
        thumb=rgb[::10,::10]
        fresh=self.last_thumb is None or not np.array_equal(self.last_thumb,thumb)
        self.last_thumb=thumb.copy()
        if (self.lost or not fresh or not self.cleared or elapsed<48 or angle>.45 or
            len(self.evidence)==before or not self.log or self.log[-1][0]!=elapsed):
            self.discs.clear()
            return False
        _,edge,shift,x,y=self.evidence[-1]
        top=rectify(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),camera(q),.81)
        center=screen([x,y])
        j,r,s=ring(top,center)
        dx,dy=j-center
        if self.discs and elapsed!=self.discs[-1][0]+4:self.discs.clear()
        self.discs.append([elapsed,edge,shift,dx,dy,s,r,x,y])
        p=np.array(self.discs)
        _,e,m,a,b,c,r,_,_=np.median(p,axis=0)
        drift=np.max(np.linalg.norm(p[:,7:9]-np.median(p[:,7:9],axis=0),axis=1))
        stable=bool(len(p)==16 and elapsed>=112 and drift<.025 and e>.30 and m<=32)
        visible=bool(texture and c>=.52 and abs(a)<=12 and abs(b)<=12)
        # Allow a pale handle only if its projected outline fits between the
        # walls for an entire stable window after the right hand has cleared.
        centered=(np.abs(p[:,3])<10)&(np.abs(p[:,4])<12)&(p[:,5]>.50)&(p[:,1]>.30)
        pale=bool(np.all(centered) and np.ptp(p[:,3:5],axis=0).max()<=6 and
                  np.ptp(p[:,6])<=3 and self.log[-1][1]>4 and self.log[-1][2]>.01)
        valid=stable and (visible or pale)
        self.disc_log.append([elapsed,e,m,a,b,c,r,drift,int(texture),int(visible),int(pale),int(valid)])
        return valid

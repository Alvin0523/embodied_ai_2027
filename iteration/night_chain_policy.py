"""From-reset old-part centering and hand clearance. Only public sensor inputs."""
from collections import deque
import numpy as np
import torch
from night_chain_geometry import (P,screen,camera,rectify,transform,arms,locate,cv2,
                                  desk,ring,DiscSeat)
from rim_follow import VisualFinish

class Centered(VisualFinish):
    """One bounded lateral calibration using the visible disc and outer tray edge.

    A sideways grasp is outside the common range of the expert wrist fit.
    The projection corrects that proxy in the direction along the table only.
    All wheel, descent and release decisions still pass through Rim / Release.
    """
    def __init__(self,coordinated=True,higher=False):
        super().__init__(coordinated,higher)
        self.original=self.offset.copy()
        self.buffer=deque(maxlen=5)
        self.events=[]
        self.vision=[]
        self.shift=None
        self.start=None
        self.last_frame=None
        self.grasp_tick=None

    def read(self,rgb,q,w):
        p=w[:3,3]+w[:3,:3]@self.original
        if not self.z-.015<p[2]<self.z+.105:return None
        rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        thumb=rgb[::6,::6]
        fresh=self.last_frame is None or not np.array_equal(thumb,self.last_frame)
        self.last_frame=thumb.copy()
        if not fresh:return None
        c=camera(q)
        top=rectify(rgb,c)
        rim=locate(top,True)
        if rim is None or rim[3] is None or rim[2]<1.7:return None
        if np.linalg.norm(rim[0]-p[:2])>.125:return None
        u=np.array([np.cos(rim[1]),np.sin(rim[1])])
        tray,e=desk(top,screen(rim[0]),rim[1])
        if e<.30 or np.linalg.norm(tray-screen(rim[0]))>32:return None
        guess=screen(p[:2])
        j,r,s=ring(rectify(rgb,c,np.clip(p[2]-.025,.81,.88)),guess)
        lateral=float((j-tray)@u)
        if s<.415 or abs(lateral)>41 or abs(j[1]-tray[1])>35:return None
        proxy=float((guess-tray)@u)
        return np.array([lateral,proxy,e,s,r,*u])

    def proposal(self,t,sample,center,p):
        if sample is None:
            if self.buffer and t-self.buffer[-1][0]>8:self.buffer.clear()
            return None
        self.vision.append([t,*sample])
        self.buffer.append([t,*sample])
        if self.shift is not None:return None
        active=np.array([r for r in self.buffer if t-r[0]<=20])
        if len(active)<3:return None
        _,dx,px,e,s,r,u,v=np.median(active,axis=0)
        # Only a coherent left-wall observation may move the target.
        if dx>=-12 or np.count_nonzero(active[:,1]<-12)<3:return None
        if np.median(np.abs(active[:,1]-dx))>6:return None
        axis=np.array([-v,-u,0.])
        axis/=np.linalg.norm(axis)
        planned=float((center-p[:2])@axis[:2])
        extra=np.clip(-dx/P-planned,0.,.060)
        if extra<.012:return None
        self.shift=axis*extra
        self.start=t
        self.events.append(dict(tick=t,action='calibrate',offset_px=float(dx),
                   planned_m=planned,shift=self.shift.tolist()))
        return self.shift

    def correct(self,rgb,q,cmd,y,vel,prob):
        assert self.grasp_tick is not None
        t=self.grasp_tick+len(cmd)
        w=transform(q,arms[1])
        if self.shift is not None:
            self.offset=self.original-w[:3,:3].T@self.shift
        prior=len(self.log)
        out=super().correct(rgb,q,cmd,y,vel,prob)
        if len(self.log)==prior:return out
        sample=self.read(rgb,q,w)
        p=w[:3,3]+w[:3,:3]@self.original
        self.proposal(t,sample,np.asarray(self.log[-1][1:3]),p)
        if self.start is None:return out
        dt=t-self.start
        # Hold descent briefly while translating to avoid dragging across a rim.
        if dt<32:
            y[:,5]=torch.maximum(y[:,5],cmd[-1,9])
        if dt<44 or (dt<96 and (self.log[-1][14]>.035 or abs(self.log[-1][15])>.021)):
            out=0.
        self.events.append(dict(tick=t,action='align',elapsed=dt,release_support=float(out),
                       hold_z=dt<32,measured_xy_m=float(self.log[-1][14])))
        return out

class Withdraw:
    """Clear an opened gripper vertically and hold an unobstructed, stable view."""
    def __init__(self,finish):
        self.finish=finish
        self.post=finish.post
        self.first=None
        self.events=[]
        self.clear=False
        self.count=0
        self.z0=None

    def __call__(self,obs,raw,prev,t,released):
        f=self.finish
        if f.allow_tick is not None:return self.post(obs,raw,prev,t,released)
        angle=float(obs['gripper_pos'][1])
        z=float(obs['eef_pos'][1,2])
        if self.first is None:
            self.first=prev.detach().clone()
            self.z0=z
        self.count=self.count+1 if angle<.45 else 0
        self.clear=bool(self.count>=3 and z-self.z0>.090)
        f.seat.cleared=self.clear
        out=self.post(obs,raw,prev,t,released)
        if f.allow_tick is not None:return out
        hold=prev.repeat(16,1)
        hold[:,15]=1.
        hold[:,16:]=0.
        if self.count>=2:
            target=float(self.first[0,9])+.145
            hold[:,9]=min(target,float(prev[0,9])+.009)
        self.events.append(dict(tick=t,action='withdraw',elapsed=t-released,opened=self.count,
               measured_dz=z-self.z0,command_dz=float(hold[0,9]-self.first[0,9]),cleared=self.clear))
        return hold

def install(p,variant):
    from phase_advance import FinalDescent
    assert variant in ('control','center','clear','both')
    p.finish.sponge=FinalDescent()
    if variant in ('center','both'):
        p.rim=Centered()
        # The absolute tick is local controller history, never a reset identifier.
        original=p.pack
        def pack(obs,raw,arm):
            p.rim.grasp_tick=p.grasp_tick
            return original(obs,raw,arm)
        p.pack=pack
    if variant in ('clear','both'):
        p.finish.seat=DiscSeat()
        p.finish.post=Withdraw(p.finish)

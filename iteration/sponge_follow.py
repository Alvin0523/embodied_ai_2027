"""After a confirmed placement, align with the sponge using both public cameras."""
from sponge_motion import F,np,Rot,cv2,green
from tray_geometry import camera,rectify,world,transform,arms
from finish_policy import torch,decode,wheels,CAMS
from geometry import encode
from collections import deque
def detect(rgb,q,prior=None):
    image=rectify(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),camera(q),.79)
    r,g,b=image.astype('f').transpose(2,0,1)
    mask=((g>r+11)&(g>b-8)&(b>r+7)&(g>140)&(r>115)).astype('uint8')
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    pts=[]
    for i,((u,v,w,h,a),(x,y)) in enumerate(zip(stats,centers)):
        if i==0 or not 110<a<930 or max(w,h)>50 or min(w,h)<7:continue
        pos=world([x,y])
        if not .18<pos[0]<.78 or not -.6<pos[1]<.28:continue
        distance=np.linalg.norm(pos-prior) if prior is not None else 0.
        if distance>.1:continue
        cells=np.argwhere(labels==i)
        m,e=np.linalg.eigh(np.cov(cells.T))
        if m[1]<1.5*m[0]:continue
        yaw=np.arctan2(e[1,-1],e[0,-1])
        yaw=(yaw+np.pi/2)%np.pi-np.pi/2
        pts.append((a-3500*distance,pos,yaw))
    if not pts:return
    _,pt,yaw=max(pts,key=lambda p:p[0])
    return pt,yaw

class Sponge:
    def __init__(self,aligned,strong):
        for filename in ['sponge-contact','sponge-motion','rim-drive','marker']:
            with np.load(F/(filename+'.npz')) as d:
                if filename=='sponge-contact':
                    self.offset=d['offset'];self.bias=d['bias'];self.med=d['med']
                    self.z=float(d['z']);self.pose=d['orientation']
                    self.lo=d['lo'];self.hi=d['hi']
                elif filename=='sponge-motion':
                    self.high=float(d['high']);self.lift=d['lift'];self.screen=d['screen']
                    if aligned:self.pose=d['aligned']
                elif filename=='rim-drive':self.drive=d['gain'];self.speed=d['limit']
                else:self.gain=d['gain'];self.limit=d['limit']
        self.views=deque(maxlen=4)
        self.missing=0;self.approach=None
        self.strong=strong;self.history=[];self.log=[]
        self.variant=('aligned' if aligned else 'mean')+('-central' if strong else '-wide')
    @torch.inference_mode()
    def act(self,policy,obs,raw,prev,t,y,flag):
        q=raw[0].numpy()
        w=transform(q,arms[1]);last=encode(prev,None,'absolute6')[0].numpy()
        cur=w[:3,3]+w[:3,:3]@self.offset
        wrist=green(obs[CAMS[2]])
        candidate=False
        vel=torch.zeros_like(y[:,18:21])
        hand=last[3:6].copy();ori=last[12:18].copy()
        if policy.close_tick is None:
            pt=detect(obs[CAMS[0]],q,self.views[-1][0] if self.views else None)
            if pt is not None:
                self.views.append(pt);self.missing=0
            else:self.missing+=1
            if self.missing>7:
                from packing_continuity import final_wrist_sample
                if not final_wrist_sample(getattr(self,'confirm_wrist',False),self.missing,policy.close,wrist):
                    self.views.clear()
            if len(self.views)>=3 and (self.missing==0 or wrist is not None):
                xy=np.median([r[0] for r in self.views],axis=0)
                yaw=(self.axis.update(self.views) if hasattr(self,'axis')
                     else np.median([r[1] for r in self.views]))
                angle_ok=True
                if hasattr(self,'wrist_angle') and wrist is not None and wrist[2]>=150:
                    yaw,angle_ok=self.wrist_angle.update(t,obs[CAMS[2]],w[:3,:3],self.pose,yaw)
                rot=Rot.from_rotvec([0.,0.,yaw]).as_matrix()@self.pose
                target=np.r_[xy,self.z]-rot@self.offset
                spread=.18 if self.strong else .75
                low=self.med+spread*(self.lo-self.med);high=self.med+spread*(self.hi-self.med)
                rest=target-np.clip(target,low,high)
                drive=np.clip(rest[:2]*self.drive,-.25,.25)
                drive[np.abs(drive)<.018]=0.
                # Stop translating once the measured fingertips are over the sponge.
                # A preferred wrist workspace should not pull an aligned grasp away.
                if self.missing or np.linalg.norm(cur[:2]-xy)<.046:drive*=0.
                vel[:,:2]=torch.as_tensor(drive)
                distance=np.linalg.norm(cur[:2]-xy)
                dest=np.clip(target,self.lo,self.hi)+self.bias
                if distance>.048 or np.linalg.norm(drive)>.06:dest[2]=max(dest[2],self.high)
                if hasattr(self,'servo') and wrist is not None and not self.missing and 105<=wrist[2]<740 and distance<.10 and np.linalg.norm(drive)<.04:
                    # A bounded residual in wrist coordinates helps during approach.
                    # Preserve the original contact test and closure target near grasp.
                    from sponge_servo_fit import basis
                    delta=w[:3,:3]@(basis(wrist,w[:3,:3],w[2,3])@self.servo)
                    local=w[:3,3]+delta
                    shift=np.clip(local-dest,[-.035,-.035,-.018],[.035,.035,.018])
                    if distance>.048:shift[2]=max(0,shift[2])
                    self.corrections.append([t,*wrist,*shift])
                    dest=dest+.7*shift
                hand+=np.clip(self.gain*(dest-hand),-self.limit,self.limit)
                ori+=(rot[:2].flatten()-ori)*self.gain.mean()
                on=bool(wrist is not None and abs(wrist[0]-self.screen[1,0])<10 and abs(wrist[1]-self.screen[1,1])<10 and wrist[2]>.60*self.screen[0,2])
                recent=np.array([r[0] for r in self.views])
                stationary=np.max(np.linalg.norm(recent-xy,axis=1))<.022
                candidate=angle_ok and on and stationary and distance<.046 and abs(cur[2]-self.z)<.040 and np.linalg.norm(drive)<.04
                self.history.append([t,*xy,yaw,*cur,*target,*drive,*(wrist if wrist is not None else [-1]*3),int(candidate)])
            policy.close=policy.close+1 if candidate else 0
            if policy.close>=2:
                self.approach=hand.copy();policy.close_tick=t
                print('Next grip command',t,flush=True)
        else:
            # Keep a closed hand stationary until it is measured closing, then
            # use the median post-grasp displacement learned from demonstrations.
            vel.zero_()
            if float(obs['gripper_pos'][1])>1.0 and t-policy.close_tick<120:
                hand+=np.clip(self.gain*(self.approach+self.lift-hand),-self.limit,self.limit)
        y[:,3:6]=torch.as_tensor(hand);y[:,12:18]=torch.as_tensor(ori)
        grip=torch.where(flag[:,:2]>0,-1.,1.)
        grip[:,1]=1. if policy.close_tick is None else -1.
        self.log.append([t,len(self.views),self.missing,*hand,*vel[0].tolist(),int(policy.close_tick is not None)])
        out=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)
        return out

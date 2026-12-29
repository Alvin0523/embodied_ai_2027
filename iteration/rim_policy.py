"""Image feedback to center the carried part. No simulator poses, labels or replay here."""
from collections import deque
import torch
from tray_geometry import np,cv2,transform,arms,locate,rectify,camera,Path
from geometry import encode
from pack_gate import Release

class RimRelease(Release):
    def __init__(self):
        super().__init__()
        # Replace the two integrated wheel-distance priors with current visual evidence.
        # Keep measured wrist, descent, loading and velocity checks.
        self.lo[3:]=-np.inf
        self.hi[3:]=np.inf

class Rim:
    def __init__(self,coordinated,higher):
        root=Path('out/finish')
        with np.load(root/'rim-fit.npz') as d:
            self.offset=d['offset']; self.z=float(d['upper' if higher else 'z'])
            self.lo=d['lo']; self.hi=d['hi']; self.bias=d['bias']; self.med=d['med']
            self.tol=float(d['tolerance'])
        with np.load(root/'marker.npz') as z:
            self.gain=z['gain'];self.limit=z['limit']
        self.coordinated=coordinated
        self.rotation=('center' if coordinated else 'wide')+('-upper' if higher else '-fit')
        self.history=deque(maxlen=3);self.log=[]
        self.grasp=None;self.missing=0

    def observe(self,q,angle):
        if self.grasp is None and 1.5<angle<1.66:
            self.grasp=transform(q,arms[1])[:3,:3]

    def correct(self,rgb,q,cmd,y,vel,prob,*,tracked=None):
        prev=encode(cmd[-1:],None,'absolute6')[0].numpy()
        w=transform(q,arms[1])
        if tracked is None:
            view=locate(rectify(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),camera(q)))
        else:
            view=tracked
        if view is None or view[3] is None or view[2]<2.:
            self.missing+=1
            if self.missing>2:self.history.clear()
        else:
            self.history.append(view[0]);self.missing=0
        vel.zero_()
        y[:,3:6]=torch.as_tensor(prev[3:6])
        y[:,12:18]=torch.as_tensor(prev[12:18])
        if len(self.history)<3 or self.missing or self.grasp is None:return 0.
        center=np.median(self.history,axis=0)
        if np.max(np.linalg.norm(self.history-center,axis=1))>.062:return 0.
        pos=w[:3,3]
        part=pos+w[:3,:3]@self.offset
        delta=np.r_[center,self.z]-part
        goal=np.r_[center,self.z]-self.grasp@self.offset
        # Distribute correction between the base and the arm. Gains are fitted to
        # the final 110 demo ticks, capped at the 90th percentile forward speed.
        spread=.18 if self.coordinated else 1.
        low=self.med+spread*(self.lo-self.med)
        high=self.med+spread*(self.hi-self.med)
        rest=goal-np.clip(goal,low,high)
        drive=np.clip(rest[:2]*[.8646,1.2904],-.1754,.1754)
        drive[np.abs(drive)<.014]=0.
        vel[:,:2]=torch.as_tensor(drive)
        err=np.linalg.norm(delta[:2])
        dest=np.clip(goal,self.lo,self.hi)+self.bias
        if err>self.tol*1.5 or np.linalg.norm(drive)>.065:
            dest[2]=max(dest[2],prev[5])
        # Correct residual tracking error without integrating through a contact.
        bias=np.clip(prev[3:6]-pos,-.025,.025)
        dest+=.55*(bias-self.bias)
        move=np.clip(self.gain*(dest-prev[3:6]),-self.limit,self.limit)
        y[:,3:6]=torch.as_tensor(prev[3:6]+move)
        turn=(self.grasp[:2].flatten()-prev[12:18])*self.gain.mean()
        y[:,12:18]=torch.as_tensor(prev[12:18]+turn)
        self.log.append([len(cmd),*center,*part,*goal,*pos,*drive,err,delta[2],prob,view[2]])
        # Empirical inlier support replaces the weak time-based release head.
        return float(np.exp(-.5*(err/self.tol)**2)) if err<self.tol and abs(delta[2])<.029 else 0.

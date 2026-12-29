"""Development-only monotonic first-wall check from the live head view.
A retained pad may return to the same wall at most once. No scoring API.
"""
from pathlib import Path
from collections import deque
import json,cv2,numpy as np,torch
from scipy.spatial.transform import Rotation
from tray_geometry import camera,arms,transform,pixels
from hybrid_wipe import _fresh
D=Path('out/recheck/field')
HOME=Path('.cache/hub/models--depth-anything--Depth-Anything-V2-Small-hf/snapshots')
class Surface:
    def __init__(self,device='cuda'):
        from transformers import AutoImageProcessor,AutoModelForDepthEstimation
        fit=json.loads((D/'near-risk-34.json').read_text())
        assert fit['kind']=='development' and fit['trained']==34
        self.fit=fit
        root=HOME/fit['model']
        self.pre=AutoImageProcessor.from_pretrained(root,local_files_only=True)
        self.model=AutoModelForDepthEstimation.from_pretrained(root,local_files_only=True,use_safetensors=True).to(device).eval()
        self.device=device
        self.buffer=deque(maxlen=4)
        self.samples=[]
        self.log=[]
        self.risk=False
        self.retried=False
        self.pending=0.
    @torch.inference_mode()
    def measure(self,q,rgb):
        pix=self.pre(images=rgb,return_tensors='pt')['pixel_values']
        pred=self.model(pixel_values=pix.to(self.device)).predicted_depth[0].cpu().numpy()
        return feature(q,rgb,pred)
    def estimate(self):
        assert len(self.samples)==4
        x=np.array(self.samples)
        v=np.r_[x.mean(0),x[-1]-x[0]]
        f=self.fit
        return float(np.clip((v-f['mu'])/f['std'],-3,3)@f['w']+f['b'])
    def update(self,controller,obs,prev,a,sample,tips,local,frame):
        p=controller.pressure
        if self.retried and not getattr(self,'aligning',False):return a
        if p is None or p.halt is not None or controller.sides is not None:return a
        t=p.age-4
        if p.phase=='wall':
            self.buffer.append((t,obs['joint_pos'].copy(),obs['first_person_camera_rgb'].copy()))
            return a
        if getattr(self,'aligning',False):
            # Re-arm at rest. Keep the original withdrawal event out of
            # the current contact state even if the second press times out.
            if p.phase!='settle' or t-self.rearm>112:
                controller._fail('retry did not settle at a safe clearance')
                return a
            if self.ready<3:p.clear=p.age
        elif p.wall_touch is None or p.phase not in ('dwell','exit'):return a
        if (not _fresh(sample) or not controller.gate.retained() or abs(sample['angle']-p.load)>.030
                or np.linalg.norm(a[7:10]-local)>.073):return a
        dt=t-p.wall_touch if p.wall_touch is not None else -1
        if p.phase=='dwell' and not self.retried:
            if dt==0:
                for tick,q,img in self.buffer:
                    if tick==t-12:self.samples=[self.measure(q,img)]
            if dt in (4,20,36):
                self.samples.append(self.measure(obs['joint_pos'],obs['first_person_camera_rgb']))
            if dt==36 and len(self.samples)==4 and all(x is not None for x in self.samples):
                estimate=self.estimate()
                self.risk=estimate<.50
                self.log.append(dict(tick=controller.diag,estimated=estimate,flagged=self.risk))
        if p.phase=='exit' and self.risk and not self.retried:
            # Complete a real unloading movement with a stable grasp before
            # adjusting the sponge. Maintain the original face, not a shortcut.
            dx=tips[1,0]-p.depart[0]
            if (.016<dx<.049 and .064<tips[1,2]-p.bottom<.130 and
                    np.linalg.norm(tips[1,:2]-p.origin[:2])<.28):
                self.retried=True
                old=p.wall_touch
                p.wall_touch=None
                p.wall=None
                self.pending=.118
                self.rearm=p.age
                self.ready=0
                self.aligning=True
                p.phase='settle'
                p.clear=p.age
                p.still=0
                self.log.append(dict(tick=controller.diag,unloaded=float(dx),retry=True,prior_contact=int(old)))
        if p.phase=='settle' and self.aligning:
            rot=Rotation.from_quat(a[10:14])
            measured=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
            error=(Rotation.from_matrix(frame.T@measured).inv()*rot).magnitude()
            if self.pending<=1.e-5:
                safe=(error<.18 and .060<tips[1,2]-p.bottom<.140 and
                      np.linalg.norm(local-a[7:10])<.046)
                self.ready=self.ready+1 if safe else 0
                if self.ready>=3:
                    self.aligning=False
                    self.log.append(dict(tick=controller.diag,rearmed=True,lag=float(error)))
            elif error<.30:
                # Positive shaft roll tips the jaw's world azimuth toward
                # the more open shoulder configuration in this convention.
                step=min(.020,self.pending)
                a[10:14]=(rot*Rotation.from_rotvec([step,0.,0.])).as_quat()
                self.pending-=step
        return a

def feature(q,rgb,pred):
    w=transform(q,arms[1]);c=camera(q)
    disp=w[:3,3]-.28*w[:3,0]
    u,v=np.rint(pixels(c,disp)).astype(int)
    if not (44<=u<596 and 35<=v<445):return None
    yy,xx=np.ogrid[:480,:640]
    region=(xx-u)**2+(yy-v)**2<34**2
    r,g,b=rgb.astype('f').transpose(2,0,1)
    visible=region&(g-r>20)&(b-r>15)&(g>65)&(abs(g-b)<69)
    y,x=np.where(visible)
    if len(x)<10:return None
    cx,cy=np.median(x),np.median(y)
    if not (38<cx<597 and 12<cy<468):return None
    p=cv2.resize(pred,(640,480),interpolation=cv2.INTER_LINEAR)
    lo,hi=np.percentile(p,[5,95])
    scale=max(hi-lo,.001)
    center=(xx-cx)**2+(yy-cy)**2<8**2
    depth=float(np.median(p[visible]))
    band=abs(yy-cy)<10
    dep=np.r_[depth,(depth-lo)/scale,np.std(p[center])/scale,
              [(np.median(p[band&(xx>cx+k-6)&(xx<cx+k+6)])-depth)/scale for k in (-30,20,35)]]
    return dep if np.isfinite(dep).all()else None

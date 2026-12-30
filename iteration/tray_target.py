"""Fit a tabletop wrist goal and transport feedback with the sponge as a visual reference."""
from finish_pack import F,torch,np,cv2,image,compact
from geometry import decode
from pathlib import Path
def marker(rgb):
    y=rgb.astype(np.float32)
    red,g,b=y.transpose(2,0,1)
    mask=((g>red+8)&(g>=b-6)&(g>120)&(red>100))
    mask[:30]=False
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    scores=[]
    for (u,v,w,h,a),(x,y) in zip(stats[1:],centers[1:]):
        if not 3<=a<=44 or max(w,h)>10 or min(w,h)<2 or abs(x-30)>16 or y<35:continue
        scores.append((a-.23*abs(x-29)-.18*abs(y-46),x,y))
    return max(scores)[1:] if scores else None
def phi(xy):
    x,y=(np.array(xy).T-np.array([[29],[46]]))/6
    return np.array([x*0+1,x,y,x*y,x*x,y*y]).T
def train():
    cv2.setNumThreads(1)
    d=torch.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    j=torch.where(d['after']==0)[0]
    xy=[marker(im) for im in d['im'][j,0].numpy()]
    keep=[i for i,v in enumerate(xy) if v is not None]
    j=j[keep];x=phi([xy[i] for i in keep])
    gt=d['x'][j,18:36].numpy()[:,[3,4,5,12,13,14,15,16,17]]
    val=d['dev'][j].numpy();mask=~val
    for k in range(5):
        w=np.linalg.solve(x[mask].T@x[mask]+np.eye(6)*.05,x[mask].T@gt[mask])
        e=np.linalg.norm((x@w-gt)[:,:2],axis=1)
        mask=(~val)&(e<.14)
    print('fit',mask.sum(),val.sum(),np.round(np.percentile(e[val],[25,50,75,90]),3),'control',np.median(np.linalg.norm(gt[val,:2]-gt[mask,:2].mean(0),axis=1)),flush=True)
    js=torch.where((d['after']>=-70)&(d['after']<=-4)&~d['dev'])[0]
    end=js-d['after'][js]//4
    assert torch.equal(d['episode'][js],d['episode'][end])
    pos=d['x'][:,21:24]
    rem=pos[end]-pos[js]
    act=d['target'][js,3,3:6]-pos[js]
    gain=((rem*act).sum(0)/(rem*rem).sum(0)).clamp(.01,.6)
    limit=torch.quantile(act.abs(),.96,dim=0)
    print('learned gain',gain,'limit',limit,flush=True)
    np.savez(F/'marker.npz',w=w,mean=gt[mask].mean(0),gain=gain.numpy(),limit=limit.numpy(),lo=np.percentile(gt[mask],1,axis=0),hi=np.percentile(gt[mask],99,axis=0))
    for i in [0,6]:
        f=next((F/'assisted').glob(f'a2-{i}-*'))
        cap=cv2.VideoCapture(str(next(f.rglob('first_person_camera_rgb.mp4'))))
        for t in ([812,840,880,912] if i==0 else [960,1020,1080,1160]):
            cap.set(1,t);im=compact(image(cap.read()[1][:,:,::-1]))
            q=marker(im)
            print(i,t,q,np.round(phi([q])@w,3) if q else None)
        cap.release()
if __name__=='__main__':train()

class Feedback:
    def __init__(self,rotation):
        from collections import deque
        self.history=deque(maxlen=7);self.log=[]
        z=np.load(F/'marker.npz')
        self.w=z['w'];self.gain=torch.tensor(z['gain'])
        self.limit=torch.tensor(z['limit'])
        self.rotation=rotation
        self.lo=z['lo'];self.hi=z['hi']
    def correct(self,head,cmd,y,vel,prob,arm):
        from geometry import encode
        pt=marker(compact(image(head)))
        if pt is not None:self.history.append((phi([pt])@self.w)[0])
        if not self.history:return 0.
        goal=torch.tensor(np.clip(np.median(self.history,axis=0),self.lo,self.hi)).float()
        prev=encode(cmd[-1:],None,'absolute6')[0]
        error=goal[:3]-prev[3:6]
        # A least-squares feedback policy trained on the last 70 ticks of approach.
        move=(self.gain*error).clamp(-self.limit,self.limit)
        y[:,3:6]=prev[3:6]+move
        rot=goal[3:] if self.rotation=='fit' else encode(cmd[min(32,len(cmd)-1):min(32,len(cmd)-1)+1],None,'absolute6')[0,12:18]
        y[:,12:18]=torch.lerp(prev[12:18],rot,float(self.gain.mean()))
        err=float(np.linalg.norm(goal[:3].numpy()-arm))
        self.log.append([len(cmd),*goal.tolist(),err,prob])
        if len(self.history)<3 or err>.064:return 0.
        return prob

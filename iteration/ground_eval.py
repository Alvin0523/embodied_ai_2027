"""Autonomous control with visual base and contact-stage selection."""
from ground_arm import *
from collections import deque
from temporal_blend import blend
from policy import Policy
from benchmark import run
from live_model import wheels,atomic
import py_trees as bt
from eval_galbot import ck

class Phase(bt.behaviour.Behaviour):
    def __init__(self,router,k,name):
        super().__init__(name=name)
        self.k=k;self.router=router
    def update(self):
        if self.router.probs.argmax()!=self.k:return bt.common.Status.FAILURE
        self.router.selected=self.k
        return bt.common.Status.SUCCESS

class Router:
    def __init__(self):
        self.probs=None
        names=['Approach','Lift lid','Reach part','Transport part','Release']
        self.tree=bt.composites.Selector('Contact stage',memory=False,children=[Phase(self,j,n) for j,n in enumerate(names)])
    def tick(self,p):
        self.probs=p if self.probs is None else .55*p+.45*self.probs
        self.tree.tick_once()
        return self.selected

class Robot:
    def __init__(self,kind,seed):
        self.kind=kind
        self.m=vision(seed)
        if kind=='native':
            self.arm=Native()
            self.ad,self.mu,self.sd,self.mode=restore(self.arm,seed)
        else:
            self.arm=Policy(Path(Path('pilot/lid-root').read_text().strip())/'contact-2/decoder.pt','cuda')
    def reset(self):
        self.trace=[]
        self.tree=Router()
        self.history=deque(maxlen=4)
        self.last=None
    @torch.inference_mode()
    def predict(self,obs):
        x=torch.tensor(np.stack([cv2.resize(obs[c],(96,72),interpolation=cv2.INTER_AREA) for c in CAMS]))[None].cuda()
        state=torch.tensor(obs['joint_pos']).float().reshape(1,77)
        v,g,ph,goal,ctx=self.m(scale(x),pose(state).cuda())
        stage=self.tree.tick(ph.softmax(-1)[0].cpu().numpy())
        if self.kind=='native':
            d=self.arm.inputs(obs)
            d['context']=ctx
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=self.arm.infer(d,condition(d,self.ad))
            a=decode(F.pad(z.float()*self.sd+self.mu,(0,6)),fk(state).cuda(),self.mode)[0].cpu().numpy()
        else:a=self.arm.predict(obs)
        if self.kind!='control':
            a[:,16:]=wheels(v[0]).cpu().numpy()
            a[:,14:16]=torch.where(g[0]>0,-1.,1.).cpu().numpy()
        if self.kind!='control' and self.last!=stage:self.history.clear()
        self.last=stage
        self.history.append(a)
        b=blend(self.history,4,.7)
        assert np.isfinite(b).all() and b.shape==(16,20)
        self.trace.append(np.r_[stage,ph.softmax(-1)[0].cpu().numpy(),goal[0].cpu().numpy(),np.asarray(obs['gripper_pos']).flatten(),b[:4].flatten()])
        return b
def main(kind,seed,count,steps):
    torch.manual_seed(seed)
    dest=ROOT/'eval'/f"{kind}-{seed}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir(parents=True)
    atomic(dest/'config.json',dict(kind=kind,seed=seed,base_checkpoint=ck,steps=steps,trials=count,prefix=4,hz=50))
    robot=Robot(kind,seed)
    for j in range(count):
        if (ROOT/'STOP').exists():break
        robot.reset()
        path=dest/f'trial-{j}'
        try:r=run(robot,path,4,steps,rate=50)
        finally:
            if robot.trace:np.save(path/'trace.npy',np.stack(robot.trace))
        trace=np.stack(robot.trace)
        cmd=trace[:,-80:].reshape(-1,20)
        r.update(phase_counts=np.bincount(trace[:,0].astype(int),minlength=5).tolist(),
            speed=float(np.linalg.norm(velocity(cmd[:350])[:,:2],axis=1).mean()),
            close_ticks=int((cmd[:,15]<0).sum()),right_max=float(trace[:,13].max()))
        atomic(path/'diagnostics.json',r)
if __name__=='__main__':main(sys.argv[1],*map(int,sys.argv[2:]))

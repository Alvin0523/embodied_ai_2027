"""Help the held-sponge policy return to its demonstration distribution using wheel odometry."""
from transfer_wipe_fit import travel,W,np
import torch
class Transfer:
    def __init__(self,mode):
        assert mode in (' + base',' + base and wrist',' + earlier transfer',' + earlier base and wrist')
        with np.load(W/'transfer-v2.npz') as z:
            assert z['train']>=600 and z['dev']>=32 and not bool(z['use'])
            self.goal=z['y0'];self.gain=z['gain'];self.vmax=z['vmax']
            self.pose=torch.tensor(z['pose'],dtype=torch.float32)
        self.wrist='wrist' in mode
        self.log=[]
    def correct(self,cmd,close,arm,ref,cap,y,vel):
        # The integration starts when the fingers close. No labels, time schedule of actions,
        # scene transform or object positions are available here.
        x=travel(np.concatenate(cmd)[close:])[-1]
        d=self.goal-x
        a=x[2];c,s=np.cos(a),np.sin(a)
        d[:2]=np.array([[c,s],[-s,c]])@d[:2]
        prior=np.clip(d*self.gain,-self.vmax,self.vmax)
        # Keep a small camera-driven component. During the final reach use the
        # learned arm prediction with bounded feedback toward its training workspace.
        vel[:]=torch.as_tensor(prior,dtype=vel.dtype)*.87+vel*.13
        if self.wrist:
            bias=self.pose-ref[0,3:6]
            if np.linalg.norm(d[:2])>.20:bias[2]=0.
            move=y[:,3:6]-ref[:,3:6]+.10*bias
            y[:,3:6]=ref[:,3:6]+torch.clamp(move,-cap[3:6],cap[3:6])
        self.log.append([4*len(cmd),*x,*d,*prior,*arm[0,3:6].tolist()])

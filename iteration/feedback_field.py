"""Observation-conditioned opening. No access to the expert bank, scene IDs or episode clock."""
import numpy as np
from g1_world_codec import observe,decode
from feedback_field_fit import D,project
V=np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],dtype=float)

class Field:
    def __init__(self,inner,mode,support,blend=0.):
        z=np.load(D/f'style-{mode}-{support}.npz')
        assert z['mode']==mode and z['support']==support and z['kind']=='train'
        centers=z['centers']
        A=np.exp(-.5*((np.linspace(0.,1.,int(z['points']))[:,None]-centers[None,:])*(len(centers)-1)/1.3)**2)
        A/=A.sum(1,keepdims=True)
        y=A@z['W']
        self.q=project(y[:,:22])
        self.sigma=np.clip(y[:,46:],.014,.058)
        self.policy=y[:,:46]
        self.u=0.
        self.inner=inner
        self.blend=blend
        self.log=[]

    def __getattr__(self,k):return getattr(self.inner,k)

    def infer(self,s):
        # Local posterior over the learned motion, conditioning both hands and
        # the actual vehicle. Do not integrate episode time as a phase input.
        fea=project(s)
        j=np.arange(max(0,int(self.u)-3),min(len(self.q),int(self.u)+9))
        err=fea-self.q[j]
        n=(err/self.sigma[j])
        cost=np.sum(np.minimum(n*n,6+np.abs(n)),axis=1)
        j0=int(self.u+.5)
        lag=np.linalg.norm(fea-self.q[j0])
        # Expected progress for one chunk is downweighted when tracking poorly.
        # Near a stall require measured forward evidence to leave the region.
        v=np.clip((.19-lag)/.112,0.,1.)
        weights=-.5*(cost*.65+((j-self.u-2*v)/1.51)**2)
        probability=np.exp(weights-weights.max())
        probability/=probability.sum()
        self.u=float(np.clip(probability@j,self.u,min(self.u+4.6,len(self.q)-1)))
        i=min(int(self.u),len(self.q)-2)
        x=self.u-i
        return (1-x)*self.policy[i]+x*self.policy[i+1],lag,float(v)

    def act(self,s,B):
        m,lag,v=self.infer(s)
        a=m[22:].copy()
        R=B[:2,:2]
        e=R.T@(m[18:20]-s[18:20])
        yaw=R.T@m[20:22]
        dyaw=np.arctan2(yaw[1],yaw[0])
        # Re-express the lifted wrist at the measured root. Far outside the
        # training support prioritize alignment and keep wrists root-relative.
        ref=B.copy()
        w=np.clip((np.linalg.norm(e)-.024)/.073,0.,1.)
        ref[:2,3]+=R@(e*w)
        c,h=np.cos(w*dyaw),np.sin(w*dyaw)
        ref[:2,:2]=R@np.array([[c,-h],[h,c]])
        cmd=decode(a,ref)
        body=a[-4:]@V/4.
        body*=v*np.clip((len(self.q)-1-self.u)/4.,0.,1.)
        body[:2]+=np.clip(5.2*e,-.50,.50)
        body[2]+=np.clip(4.8*dyaw,-.52,.52)
        cmd[-4:]=V@np.clip(body,-1.15,1.15)
        self.log.append([self.u,float(lag),v,*s[18:].tolist(),*e.tolist(),float(dyaw),*body.tolist()])
        return cmd

    def step(self,policy,obs):
        import torch
        out=self.inner.step(policy,obs)
        if policy.authorized:return out
        s,B=observe(np.asarray(obs['joint_pos']),np.asarray(obs['eef_pos']),np.asarray(obs['eef_quat']))
        cmd=self.act(s[-22:],B)
        if self.blend:
            for j in (0,7):
                cmd[j:j+3]+=self.blend*np.clip(out[0,j:j+3]-cmd[j:j+3],-.05,.05)
        # Preserve the original pickup interlock. Grasp initiation stays with
        # its vision-conditioned head, after corroborated lid clearance.
        cmd[14:16]=out[0,14:16]
        assert cmd[15]>0 and np.isfinite(cmd).all() and np.max(abs(cmd[16:]))<3.
        out=out.copy()
        out[:4]=cmd
        policy.cmd[-1]=torch.from_numpy(out[:4].copy())
        policy.trace[-1]=(out[:4].copy(),None,policy.trace[-1][2])
        return out

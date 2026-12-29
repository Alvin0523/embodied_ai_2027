"""Bounded corrections from two independent fits. Only causal inputs reach the actor."""
from intent_goal import Intent,ROOT,AXES,torch
class Correction:
    def __init__(self,mode):
        assert mode in ('fixed','event')
        self.heads=[]
        for seed in (110,111):
            z=torch.load(ROOT/f'{mode}-{seed}.pt',weights_only=True,map_location='cpu')
            assert z['report']['mode']==mode and z['report']['seed']==seed
            net=Intent()
            net.load_state_dict(z['state'])
            self.heads.append((net.eval(),z))
        self.history=[]
        self.hold=0
    @torch.inference_mode()
    def __call__(self,x,cmd,y):
        assert x.shape==(1,402)
        last=cmd[-1,AXES]
        val=torch.cat([x,last[None]-x[:,384:390]],1)
        acts=[];probs=[];goals=[]
        for net,z in self.heads:
            logits,goal,act=net(((val-z['mx'])/z['sx']).clamp(-5,5))
            probs.append(logits.softmax(1)[0])
            acts.append(act[0]*z['sa']+z['ma'])
            goals.append(goal[0]*z['sg']+z['mg'])
        p=torch.stack(probs).mean(0)
        step=torch.stack(acts).mean(0)
        # Never let a phase classifier authorize a reach or change the base.
        # Pause right translation when both fits see support. Other decisions
        # stay with the same observation-driven policy and its independent gate.
        self.hold=self.hold+1 if min(float(q[3]) for q in probs)>.68 else 0
        if self.hold>=2:
            proposal=last.clone()
            blend=.65
        else:
            proposal=last+step
            blend=.32
        # Bounded per-wrist change, rotations, grippers and wheels are untouched.
        u=((proposal-y[0,:6])*blend).reshape(2,3)
        residual=(u*(.012/u.norm(dim=-1,keepdim=True).clamp_min(.012))).flatten()
        y=y.clone()
        y[:,:6]+=residual
        if self.hold>=2:y[0,3:6]=last[3:6]
        self.history.append(dict(t=len(cmd),phase=p.tolist(),hold=self.hold>=2,
              delta=residual.tolist(),goal=torch.stack(goals).mean(0).tolist()))
        assert torch.isfinite(y).all()
        return y
if __name__=='__main__':
    from intent_goal import data
    x,s,_,_,_,va,_=data()
    for mode in ('fixed','event'):
        head=Correction(mode)
        for j in va[::3]:
            cmd=torch.zeros(84,20)
            cmd[-1,AXES]=x[j,384:390]+x[j,402:]
            y=torch.randn(4,21)
            y[:,:6]=cmd[-1,AXES]+.02*torch.randn(4,6)
            out=head(x[j:j+1,:402],cmd,y)
            assert torch.equal(out[:,6:],y[:,6:])
            assert (out[0,:3]-y[0,:3]).norm()<.01201
            if head.history[-1]['hold']:assert torch.equal(out[0,3:6],cmd[-1,AXES[3:]])
            else:assert (out[0,3:6]-y[0,3:6]).norm()<.01201
        print(mode,len(head.history),'checked',sum(z['hold'] for z in head.history),'holds')


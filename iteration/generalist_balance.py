"""V5 fit-only objective. Inference uses the unchanged generalist_pose.Expert."""
from generalist_pose import Expert as Pose,torch,F

class Expert(Pose):
    def loss(self,d):
        if self.cue.training:d=dict(d,feedback=self.jitter(d['feedback']))
        s=self.stats
        y=d['target']
        z=(self.representation(y,d['context'],d['feedback'])-s['mu'])/s['sd']
        b=len(z)
        emb=torch.full((b,),10,device=z.device,dtype=torch.long)
        noise=torch.randn_like(z)
        t=torch.rand(b,1,1,device=z.device)
        noise[::2]=0;t[::2]=0
        st,future=self.embed(d,emb)
        pred=self.velocity(d,(1-t)*noise+t*z,t,st,emb)
        diff=(pred-(z-noise)).square()
        err=diff[:,:,:6].mean(-1)+.65*diff[:,:,6:18].mean(-1)+1.2*diff[:,:,18:21].mean(-1)+.85*diff[:,:,21:23].mean(-1)+.12*diff[:,:,23]
        # 0 is the measured-origin anchor. 0 through 3 are executed at each query.
        main=err.mean()+.5*err[::2,:4].mean()+.35*err[::2,0].mean()
        # At deterministic flow initialization the target velocity equals z.
        raw=pred[::2]*s['sd']+s['mu']
        p=self.coordinates(raw,d['context'][::2],d['feedback'][::2])
        target=y[::2]
        wrist=(p[:,:,:6]-target[:,:,:6])/s['s0']
        pose=F.smooth_l1_loss(wrist,torch.zeros_like(wrist),reduction='none')
        vel=(p[:,1:,:6]-p[:,:-1,:6]-(target[:,1:,:6]-target[:,:-1,:6]))/s['sdiff']
        speed=F.smooth_l1_loss(vel,torch.zeros_like(vel),reduction='none')
        path=pose[:,:4].mean()+.40*pose.mean()+.55*speed[:,:3].mean()+.25*speed.mean()
        # Fit the timing of signed changes from causal command feedback.
        # No classifier or threshold is used to emit an action.
        prior=-d['feedback'][::2,None,14:16]
        grip=target[:,:,21:23]
        switch=grip-torch.cat((prior,grip[:,:-1]),1)
        delta=p[:,:,21:23]-torch.cat((prior,p[:,:-1,21:23]),1)
        change=switch.abs()
        # Reset has no previous command and therefore no observed reversal.
        change[:,0]*=(d['feedback'][::2,3:7].square().sum(-1,keepdim=True)>0)
        boundary=F.smooth_l1_loss(delta,switch,reduction='none')*(1+change*1.5)
        boundary=boundary[:,:4].mean()+.35*boundary.mean()
        extra=F.smooth_l1_loss(future.float(),(d['future']-s['fm'])/s['fs'],reduction='none')
        extra=(extra.mean(-1)*d['valid']).sum()/d['valid'].sum().clamp_min(1)
        # Two deterministic t=0 flow examples in slots 0 and 2 refer to the same
        # time at horizons 4:8 and 0:4. Both right grips are steady throughout
        # the past 12 and next 16 commands. There is no inference-time blending.
        overlap=F.smooth_l1_loss(p[0,4:8,22],p[1,:4,22],reduction='mean')*d['adjacent']
        loss=main+self.spec['future']*extra+self.spec['path_loss']*path+self.spec['grip_loss']*boundary
        return loss+self.spec['agreement']*overlap,extra.detach()

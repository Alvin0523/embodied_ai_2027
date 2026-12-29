"""One-way transition after a sustained measured lift. No access to scene state or rewards."""
from guarded_pickup import Guarded
from carry_model import Carry,R,config
from carry_data import arm_state,encode,odom,state,visual,CAMS,cv2,small,torch,np
from geometry import decode
from live_model import wheels

class Placement(Guarded):
    def configure(self,pair,max_closure=1.66,min_rise=.080,event_study=False):
        from carry_events import settings
        self.min_rise=min_rise
        self.max_closure=max_closure
        assert self.guard.min_quiet>=10 and 0<=pair<4
        self.ensemble=[]
        for k in (2*pair,2*pair+1):
            z=torch.load(R/('events' if event_study else 'models')/f'{k}.pt',map_location='cpu',weights_only=True)
            assert z['info']['config']==(settings(k) if event_study else config(k))
            net=Carry()
            net.load_state_dict(z['net'])
            self.ensemble.append((net.cuda().eval(),z))
        self.carry_tick=self.release_tick=self.grasp_tick=None
        self.carry_log=[]
        self.grip_history=[]
        self.votes=0
        self.finish=None

    def held(self,pos,gripper):
        # Closing commands alone are insufficient. Require motion of the measured wrist
        # as well as a sustained response from the measured right gripper.
        if not self.authorized or not self.cmd or self.cmd[-1][-1,15]>=0:
            self.grip_history.clear()
            return False
        self.grip_history.append(float(gripper))
        if len(self.grip_history)<8:return False
        start=len(self.cmd)-len(self.grip_history)
        if not self.guard_log[start][2]:return False
        dz=pos[1,2]-self.trace[start][2][1,2]
        if dz>self.min_rise and min(self.grip_history[-3:])>1.0 and max(self.grip_history[-3:])<self.max_closure:
            self.grasp_tick=start*4
            return True
        return False

    def pack(self,obs,raw,arm):
        rgb=[obs[c] for c in CAMS]
        im=torch.from_numpy(np.stack([cv2.resize(small(x),(80,60),interpolation=cv2.INTER_AREA) for x in rgb]))[None].cuda().float()/127.5-1.
        token=self.m.build({c:obs[c][None] for c in CAMS},raw)
        v=visual(token['vl'],token['image'],self.proj).cpu()
        a=torch.cat(self.cmd[self.grasp_tick//4:]).float()
        prev=encode(a[-1:],None,'absolute6')
        body=state(odom(a),torch.tensor([len(a)]))
        x=torch.cat([v,arm,prev[:,:18],body],1)
        ys=[];fs=[]
        for net,z in self.ensemble:
            p,_=net(im,((x-z['mx'])/z['sx']).clamp(-5,5).cuda())
            y=p[0,:,:21].cpu()*z['sy']+z['my']
            if z['info']['config']['relative']:y[:,:18]+=prev[:,:18]
            ys.append(y);fs.append(p[0,:,21:].cpu())
        y=torch.stack(ys).mean(0)
        flag=torch.stack(fs).mean(0)
        vel=torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2.,2.)
        grip=torch.where(flag[:,:2]>0,-1.,1.)
        prob=float(flag[0,1].sigmoid())
        if self.finish is not None and self.use_descent:
            prob=self.finish.descent(obs,raw,a[-1:],y,prob,body,self.drop_gate)
        if hasattr(self,'rim'):
            if self.drop_gate.dropped:
                # No new placement or grasp action is permitted once the load is lost.
                vel.zero_()
                y[:,:18]=prev[:,:18]
                prob=0.
            else:
                prob=self.rim.correct(obs[CAMS[0]],raw[0].numpy(),a,y,vel,prob)
        self.votes=self.votes+1 if prob>.5 else 0
        grip[:,1]=-1.
        release=self.votes>=2
        if getattr(self,'drop_gate',None) is not None:
            release=self.drop_gate.update(float(obs['gripper_pos'][1]),arm[0,3:6].numpy(),[4*len(self.cmd),prob,*body[0,:3].tolist(),*vel[0].tolist(),*y[0,3:6].tolist()])
        if release:
            print('Release command',4*len(self.cmd),prob,flush=True)
            self.release_tick=len(self.cmd)*4
            grip[:,1]=1.
        self.carry_log.append([4*len(self.cmd),prob,*body[0,:3].tolist(),*vel[0].tolist(),*y[0,3:6].tolist()])
        return decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)

    @torch.inference_mode()
    def predict(self,obs):
        if not hasattr(self,'ensemble') or self.front_mode is None:return super().predict(obs)
        raw=torch.tensor(obs['joint_pos']).float()[None]
        arm=arm_state(raw)
        pos=arm[0,:6].reshape(2,3).numpy()
        t=len(self.cmd)*4
        if hasattr(self,'rim') and self.cmd and self.authorized and self.carry_tick is None:
            if self.cmd[-1][-1,15]<0:
                self.rim.observe(raw[0].numpy(),float(obs['gripper_pos'][1]))
            else:self.rim.grasp=None
        if self.carry_tick is None:
            if not self.held(pos,obs['gripper_pos'][1]):return super().predict(obs)
            self.carry_tick=t
            print('Carry handoff',t,'from grip',self.grasp_tick,flush=True)
        score,_=self.guard.update(obs[CAMS[0]])
        self.guard_log.append((t,score,0)) # no additional grasp can be initiated
        if self.release_tick is None:
            out=self.pack(obs,raw,arm)
        elif self.finish is not None:
            out=self.finish.post(obs,raw,self.cmd[-1][-1:].float(),t,self.release_tick)
        else:
            out=self.cmd[-1][-1:].repeat(16,1)
            out[:,16:]=0.
        assert out.shape==(16,20) and torch.isfinite(out).all()
        if self.release_tick is not None and not (out[:,15]>0).all():
            assert self.finish is not None and self.finish.allow_tick is not None
            assert self.release_tick<self.finish.allow_tick<=self.finish.close_tick<=t
        self.cmd.append(out[:4].clone())
        self.trace.append((out[:4].numpy(),None,pos.copy()))
        return out.numpy()

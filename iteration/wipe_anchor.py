"""Use the first inside grip as a remembered reference, with current public feedback."""
from recheck_dagger import predict,torch,np,fk,mat,R
class Anchor:
    def __init__(self,mode,seed,low=None,clearance=None,zone=None):
        assert mode in ('demo','aggregate','disagree','onpolicy') and seed in (0,1)
        with np.load(R/'models'/f'anchor-{mode}-{seed}.npz') as z:self.z=dict(z)
        self.log=[];self.first=None;self.last=False;self.grips=0;self.high=None
        self.clearance=clearance
        self.low=self.z['low'][2] if low is None else low
        self.zone=zone
        if zone:
            assert zone in ('left','right') and clearance is not None
            with np.load(R/'floor.npz') as f:
                self.offset=f[zone][:2].copy()
                self.low=float(f[zone][2]);self.rate=float(f['rate'])
                assert .002<self.rate<.02 and np.linalg.norm(self.offset)<.30
    @staticmethod
    def pose(obs):
        measured=mat(torch.as_tensor(obs['eef_quat'][1])).numpy()
        tip=np.array(obs['eef_pos'][1])-.21*measured[:,0]
        return tip,measured
    def observe(self,obs,out):
        closing=bool(out[0,15]<0)
        if closing and not self.last:
            self.grips+=1
            if self.first is None:
                self.first,measured=self.pose(obs)
                if self.zone:
                    link=fk(torch.as_tensor(obs['joint_pos'])[None])[0,0,1,:3,:3].numpy()
                    base=(measured*[1.,-1.,-1.])@link.T
                    self.first[:2]+=base[:2,:2]@self.offset
        self.last=closing
    def unload(self,ref,cap,y,zlag,deform,tip_z):
        # Rely on consecutive samples of compression while the gripper stays loaded.
        # Reacquire the previously measured transfer height once the pad is unloaded.
        if not hasattr(self,'withdraw'):
            consistent=zlag>self.rate and deform<.085 and abs(tip_z-self.low)<.12
            self.count=getattr(self,'count',0)+1 if consistent else 0
            if self.count>=getattr(self,'min_samples',8):self.withdraw=len(self.log)
        if hasattr(self,'withdraw'):
            up=min(self.rate,max(0.,.18*(self.high-tip_z)))
            y[:,5]=ref[0,5]+min(up,float(cap[5]))
    def correct(self,obs,ref,cap,y,vel):
        assert self.grips==2 and self.first is not None
        point,r=self.pose(obs)
        if self.high is None:
            self.start_load=float(obs['gripper_pos'][1])
            self.high=max(float(point[2]),self.clearance or 0.);self.orientation=ref[0,12:18].clone()
        # Convert the relative sensor displacement to the moving base frame.
        wrist=fk(torch.tensor(obs['joint_pos'])[None])[0,0,1].numpy()
        link=wrist[:3,:3]
        rb=(r*[1.,-1.,-1.])@link.T
        d=((self.first-point)@rb)[:2]
        radius=float(np.linalg.norm(d))
        v=predict(d,self.z)
        vel[:,:2]=.96*torch.as_tensor(v,dtype=vel.dtype)+.04*vel[:,:2]
        if self.clearance and radius>.19:
            # Wait for observed clearance. Do not force transit if the hand cannot rise.
            vel[:,:2]*=float(np.clip(1.-max(0.,self.high-point[2]-.03)/.055,0.,1.))
        vel[:,2]*=.06
        # Maintain clearance at the rim and allow downward motion only inside.
        mix=float(np.clip((.19-radius)/.095,0.,1.))
        if self.zone:
            # Level off over the target before lowering, so the sponge cannot cut across the lip.
            mix=float(np.clip((.105-radius)/.06,0.,1.))
            if radius<.12:vel[:]*=.60
        low=self.low
        if getattr(self,'local_low',False):
            # Demonstration lows are in the mobile base. The live tip is measured in world coordinates.
            base_z=float(obs['eef_pos'][1,2])-float(wrist[2,3])
            low+=base_z
        height=(1-mix)*self.high+mix*low
        dz=height-point[2]
        # Keep the learned hand in its working range. The base closes the long gap.
        change=np.r_[.10*(self.z['low'][:2]-(link@np.array([-.21,0.,0.])+ref[0,3:6].numpy())[:2])*(1.-mix)+.13*mix*d,.18*dz]
        delta=.08*(y[:,3:6]-ref[:,3:6])+torch.as_tensor(change,dtype=y.dtype)
        if self.zone and point[2]>height:
            # Actual movement can lag a command sharply during contact. Keep position
            # commands within a small tracking error and limit downward speed to the demos.
            load=float(obs['gripper_pos'][1])
            # Both values must be expressed relative to the mobile base. A rate
            # constraint can slow or stop a descent, never command a rise.
            floor=max(-self.rate,min(0.,float(wrist[2,3])-float(ref[0,5])-3*self.rate))
            if abs(load-self.start_load)>.085:floor=max(0.,floor)
            delta[:,2].clamp_(min=floor,max=0.)
            delta[:,:2].clamp_(min=-self.rate,max=self.rate)
        if getattr(self,'transport_limit',None) and radius>.19:
            # Keep the wrist from simultaneously recentering rapidly and lifting.
            # Leave the base, clearance, approach, pressure and retreat logic intact.
            speed=delta[:,:2].norm(dim=1,keepdim=True).clamp_min(1e-8)
            delta[:,:2]*=(self.transport_limit/speed).clamp_max(1.)
        y[:,3:6]=ref[:,3:6]+torch.clamp(delta,-cap[3:6],cap[3:6])
        if hasattr(self,'pivot') and radius<.40 and abs(float(obs['gripper_pos'][1])-self.start_load)<.085:
            self.orientation=self.pivot.update(ref,self.orientation,y,cap)
        if getattr(self,'dwell',False):
            # When both finger deformation and wrist lag indicate first contact,
            # relieve excess displacement and arrest lateral motion.
            zlag=float(wrist[2,3])-float(ref[0,5])
            deform=abs(float(obs['gripper_pos'][1])-self.start_load)
            if not hasattr(self,'seat') and mix>=.99 and point[2]<low+.075 and zlag>2*self.rate and deform>.012:
                self.seat=ref[:,3:6].clone()
                self.seat[:,2]+=min(self.rate,zlag-1.5*self.rate)
                self.contact_index=len(self.log)
            if hasattr(self,'seat'):
                vel.zero_()
                y[:,3:6]=self.seat
                if getattr(self,'unload_enabled',False):
                    self.unload(ref,cap,y,zlag,deform,point[2])
        y[:,12:18]=self.orientation
        self.log.append([len(self.log),*d,radius,point[2],height,*v,mix])

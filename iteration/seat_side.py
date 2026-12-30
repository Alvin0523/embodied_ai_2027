"""A14. Continue A13 with a lateral re-aim after the first settled view."""
from seat_pilot import View,trial,source,CASES,OUT,Path,Rot,np,os,sys,propose,wrist,trace,transform,arms
from scipy.spatial.transform import Slerp
SIDE=Path('out/recheck/seat-side')
def measure(q1,q2,ctr):
    a,b=wrist(q1)[:3,3],wrist(q2)[:3,3]
    v=ctr-a;w=ctr-b
    return float(np.linalg.norm(a-b)*100),float(np.degrees(np.arccos(np.clip(v@w/(np.linalg.norm(v)*np.linalg.norm(w)),-1.,1.))))
class Side(View):
    def predict(self,obs):
        dt=self.t-len(self.prefix)
        if dt<240:return super().predict(obs)
        self.t+=4
        q=obs['joint_pos'].astype('d');g=float(obs['gripper_pos'][1])
        if dt==240:
            self.start=self.commands[-1][-1].copy();self.dest=self.start.copy()
            self.why='retained first view'
            best=0.
            if g<.45:
                for off in [[-.14,0,.025],[0,-.14,.025],[.13,0,.025],[-.09,-.10,.025]]:
                    q2,_,shift=propose(q,self.target,off)
                    margin=min(trace(wrist(q2),self.target,.04))
                    cm,angle=measure(q,q2,self.target)
                    if margin<16 or angle<=best or shift[2]<0 or cm>21:continue
                    pose=transform(q2,arms[1]);pos=pose[:3,3].copy()
                    pos[2]=max(pos[2],self.start[9])
                    if np.linalg.norm(pos-self.start[7:10])>.17:continue
                    best=angle;self.dest[7:10]=pos;self.dest[10:14]=Rot.from_matrix(pose[:3,:3]).as_quat()
                    self.why='second angle'
            self.rot=Slerp([0.,1.],Rot.from_quat([self.start[10:14],self.dest[10:14]]))
        if dt%20==0:self.frames.append((dt,obs['first_person_camera_rgb'].copy(),obs['right_hand_camera_rgb'].copy(),q.copy(),g,trace(wrist(q),self.target,.04)))
        a=np.tile(self.start,(4,1))
        for i in range(4):
            x=np.clip((dt-240+i+1)/160.,0.,1.);x=x*x*(3-2*x)
            a[i,7:10]=self.start[7:10]+x*(self.dest[7:10]-self.start[7:10])
            a[i,10:14]=self.rot(x).as_quat()
            if a[i,10:14]@self.start[10:14]<0:a[i,10:14]*=-1
        assert np.isfinite(a).all() and (a[:,15]>0).all() and not a[:,16:].any() and (a[:,9]>=self.start[9]-1e-5).all()
        self.commands.append(a)
        return a
def check():
    for k in CASES:
        p,t,prefix,ctr=source(k)
        with np.load(next(OUT.glob(k+'-*/views.npz'))) as a:q=a['q'];cmd=a['cmds']
        m=Side(prefix,ctr);m.t=len(prefix)
        for i in range(120):
            obs=dict(joint_pos=q[min(i//5,len(q)-1)],gripper_pos=[0.,0.],first_person_camera_rgb=np.zeros(1),right_hand_camera_rgb=np.zeros(1))
            m.predict(obs)
        actions=np.concatenate(m.commands)
        assert np.allclose(actions[:240],cmd[-240:],atol=.0001)
        assert np.max(np.abs(np.diff(actions[:,7:10],axis=0)))<.004
        assert np.max(np.abs(np.diff(actions[:,10:14],axis=0)))<.025
        assert m.why=='second angle'
        print(k,m.why,'wrist delta cm',np.round((m.dest[7:10]-m.start[7:10])*100,1))
if __name__=='__main__':
    if sys.argv[1]=='dry':check()
    else:trial(int(os.environ['SLURM_ARRAY_TASK_ID']),Side,SIDE,580,'side')

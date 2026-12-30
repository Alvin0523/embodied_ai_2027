"""A13 assisted view experiment only. Open gripper and base stopped after handoff."""
from seat_relook import propose,wrist,trace,transform,arms,ROOT,read,atomic,O,np,stamp,json,Path,S,st
from tray_geometry import Rot
import cv2,os,sys
from scipy.spatial.transform import Slerp
from mv_schedule import pending
OUT=Path('out/recheck/seat-pilot')
CASES=('C54-10','C54-6','C53-4','C55-7')
def source(key):
    c,i=key.split('-');p=next((S/st(int(c[1:]))).glob(i+'-*/summary.json'))
    t=read(p)['release_tick']
    with np.load(p.parent/'trace.npz') as a:prefix=a['cmd'][:t+100].copy().astype('f')
    assert len(prefix)==t+100 and t%4==0 and (prefix[t:,15]>0).all()
    return p,t,prefix,np.r_[np.load(p.parent/'rim.npy')[-1,1:3],.815]
class View:
    def __init__(self,prefix,target):
        self.prefix=prefix;self.target=target;self.t=0;self.frames=[];self.commands=[];self.why='no handoff'
    def predict(self,obs):
        t=self.t;self.t+=4;dt=t-len(self.prefix)
        if dt<0:return self.prefix[t:t+4].copy()
        q=obs['joint_pos'].astype('d');grip=float(obs['gripper_pos'][1])
        if dt==0:
            self.start=self.prefix[-1].copy();self.start[16:]=0
            self.dest=self.start.copy()
            targetq,_,shift=propose(q,self.target)
            pose=transform(targetq,arms[1])
            pos=pose[:3,3].copy();pos[2]=max(pos[2],self.start[9])
            self.why='open and aimed'
            if grip>.45 or np.linalg.norm(pos-self.start[7:10])>.23 or np.linalg.norm(shift)>.23 or shift[2]<0:
                self.why='hold only'
            else:
                self.dest[7:10]=pos
                self.dest[10:14]=Rot.from_matrix(pose[:3,:3]).as_quat()
            self.rot=Slerp([0.,1.],Rot.from_quat([self.start[10:14],self.dest[10:14]]))
        if dt%20==0:
            self.frames.append((dt,obs['first_person_camera_rgb'].copy(),obs['right_hand_camera_rgb'].copy(),q.copy(),grip,trace(wrist(q),self.target,.04)))
        a=np.tile(self.start,(4,1))
        for j in range(4):
            x=np.clip((dt+j+1)/160.,0.,1.);x=x*x*(3-2*x)
            a[j,7:10]=(1-x)*self.start[7:10]+x*self.dest[7:10]
            a[j,10:14]=self.rot(x).as_quat()
            if a[j,10:14]@self.start[10:14]<0:a[j,10:14]*=-1
        assert np.isfinite(a).all() and (a[:,15]>0).all() and not a[:,16:].any() and (a[:,9]>=self.start[9]-1e-5).all()
        self.commands.append(a)
        return a
def dry():
    for key in CASES:
        p,t,prefix,ctr=source(key)
        m=View(prefix,ctr)
        with np.load(p.parent/'robot.npz') as z:q=z['q'][(t+100)//4];g=z['g'][(t+100)//4]
        obs=dict(joint_pos=q,gripper_pos=g,first_person_camera_rgb=np.zeros(1),right_hand_camera_rgb=np.zeros(1))
        assert np.array_equal(np.concatenate([m.predict(None) for _ in range(len(prefix)//4)]),prefix)
        out=np.concatenate([m.predict(obs) for _ in range(60)])
        assert np.abs(np.linalg.norm(out[:,10:14],axis=1)-1).max()<1e-5
        assert np.abs(np.diff(out[:,7:10],axis=0)).max()<.004
        assert np.abs(np.diff(out[:,10:14],axis=0)).max()<.025
        print(key,m.why,'shift',np.round(m.dest[7:10]-m.start[7:10],4),flush=True)
        assert m.why=='open and aimed'
def trial(i,controller=View,root=OUT,length=340,tag="inspect"):
    """A13 ends after the first view. Longer variants select a distinct result folder."""
    from benchmark import run
    assert pending()
    k=CASES[i];p,t,prefix,ctr=source(k)
    seed=read(p)['scene_seed']
    dest=root/f'{k}-{os.environ["SLURM_JOB_ID"]}';dest.mkdir(parents=True)
    m=controller(prefix,ctr)
    result=run(m,dest/'run',4,t+length,rate=50,local_scene_seed=seed)
    events=[json.loads(s) for s in next(dest.rglob('events.jsonl')).read_text().splitlines()]
    hits={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    cmds=np.concatenate([prefix,*m.commands])
    assert len(sent)==len(cmds)==t+length and np.allclose(cmds,sent,rtol=1e-5,atol=1e-5)
    np.savez_compressed(dest/'views.npz',cmds=cmds,**{n:np.array(a) for n,a in zip(['dt','head','wrist','q','grip','margin'],zip(*m.frames))})
    imgs=[]
    for frame in ([m.frames[0],m.frames[-1]] if length==340 else [m.frames[0],m.frames[11],m.frames[-1]]):
        imgs.append(np.hstack([cv2.resize(frame[1],(320,240)),cv2.resize(frame[2],(240,240))])[:,:,::-1])
    cv2.imwrite(str(O/('GalBot-'+tag+'-'+k+'.jpg')),np.vstack(imgs))
    row=dict(key=k,assisted=True,seed=seed,release=t/50,events=hits,actual=hits.get('3_part_in_box_stable',-1)>=t/50,reason=m.why,open=bool(max(f[4] for f in m.frames)<.45),margin=[m.frames[0][-1],m.frames[-1][-1]])
    atomic(dest/'result.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dry':dry()
    else:trial(int(os.environ['SLURM_ARRAY_TASK_ID']))

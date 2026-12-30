from feedback_near_depth import *
from feedback_depth import frames
from types import SimpleNamespace
import torch
torch.set_num_threads(2)
n=Surface(device='cpu')
for key in ('101140_0','101148_1','101180_0'):
    trial=json.loads((D/'depth-wall-v1'/(key+'.json')).read_text())
    d=next(Path('out/recheck/hybrid').glob('*/'+key.replace('_','/')))
    video=next(d.glob('run/episodes/*/*/episode_000000/first_person_camera_rgb.mp4'))
    z=np.load(d/'robot.npz')
    n.samples=[]
    for tick,rgb,x in zip(trial['ticks'],frames(video,trial['ticks']),trial['samples'],strict=True):
        dep=n.measure(z['q'][tick//4],rgb)
        assert dep is not None
        assert np.max(np.abs(dep-x['depth']))<1.e-5
        n.samples.append(dep)
    print(key,'classified',n.estimate(),'label',trial['label'])
p=SimpleNamespace(phase='exit',age=224,halt=None,load=1.15,bottom=1.,depart=np.array([.17,.0,1.08]),origin=np.zeros(3),wall_touch=130)
c=SimpleNamespace(pressure=p,sides=None,diag=2000,gate=SimpleNamespace(retained=lambda:True))
mat=Rotation.from_rotvec([0.,-1.52,0.]).as_matrix()
q=Rotation.from_matrix(mat).as_quat()
row=np.zeros(20);row[10:14]=q
obs={'eef_quat':np.array([q,Rotation.from_matrix(mat*[1.,-1.,-1.]).as_quat()])}
o=obs['eef_quat'][1]
sample=dict(angle=1.15,aligned=True,fresh=True,state='held')
n.risk=True
n.update(c,obs,row.copy(),row,sample,np.array([[0.,0.,0.],[.20,0.,1.08]]),np.zeros(3),np.eye(3))
assert n.retried and p.phase=='settle'
m=Rotation.from_quat(row[10:14]).as_matrix()
assert np.linalg.norm(m[:,0]-mat[:,0])<1.e-8 and np.cross(mat[:,1],m[:,1])[2]>0
print('one retry',n.pending)

assert p.wall_touch is None and p.wall is None and n.aligning
for _ in range(12):
    p.age+=4;c.diag+=4
    n.update(c,obs,row.copy(),row,sample,np.array([[0.,0.,0.],[.20,0.,1.08]]),np.zeros(3),np.eye(3))
assert not n.aligning and n.ready==3 and p.wall_touch is None
print('retry requires fresh contact',p.wall_touch,n.ready)
from night_wipe_policy import Lower
p.__dict__.update(mode='direct',last=np.array([.20,0.,1.08]),column=np.zeros(2),missing=0,lost=None,
                  reason=None,rate=.0075,stop=lambda t,msg:(_ for _ in ()).throw(RuntimeError(msg)),
                  gate=c.gate)
tip=np.array([.20,0.,1.08])
t=p.clear+28
for dt in (0,284):
    Lower.advance(p,t+dt,tip,np.zeros(3),np.eye(3),np.zeros(3),sample)
assert p.wall_touch is None and p.phase=='finished'
print('timeout did not inherit a prior wall touch')

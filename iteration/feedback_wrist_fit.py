"""Calibrate conditional wrist evidence after pickup. One vote per TRAIN episode."""
from pathlib import Path
import numpy as np,json
D=Path('out/recheck/field')
root=Path('out/recheck/field/wrist-contact-v1')
def data():
 out=[]
 for f in sorted(root.glob('*.json')):
    for kind,ang,d in json.loads(f.read_text()):
       out.append([int(f.stem),kind,ang,d])
 return out
samples=data()
t=np.array([k for _,k,_,d in samples])
x=np.array([v if v is not None else [0,0,0] for _,_,_,v in samples])
ep=np.array([j for j,_,_,_ in samples])
screen=np.load("out/finish/sponge-motion.npz")["screen"]
def ok(x):return (abs(x[:,0]-screen[1,0])<10)&(abs(x[:,1]-screen[1,1])<10)&(x[:,2]>.60*screen[0,2])

assert len(set(ep))==800
train=ep%5!=0
center=screen[1,:2]
m=train&(t=='y_pos')&(x[:,2]>0)&(np.abs(x[:,0]-center[0])<6)
assert m.sum()>=120
q=np.percentile(x[m],[2,10,50,98],axis=0)
lower=float(q[1,1]);area=float(q[0,2])
upper=float(q[-1,2])
out=dict(split='train',episodes=len(set(ep[train])),calibrated=int(m.sum()),center=center.tolist(),
         lower=lower,area=area,upper=upper)
extra=(np.abs(x[:,0]-center[0])<6)&(x[:,1]>=lower)&(x[:,1]<=center[1]+10)&(x[:,2]>=area)&(x[:,2]<=upper)
print('calibrated',out)
for tag in sorted(set(t)):
 j=~train&(t==tag)
 print(tag,int(j.sum()),int((ok(x)&j).sum()),int(((ok(x)|extra)&j).sum()))
path=D/'retained-wrist-v1.json'
if path.exists():assert json.loads(path.read_text())==out
else:path.write_text(json.dumps(out,indent=2))

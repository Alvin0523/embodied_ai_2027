from hybrid_dock import Dock,measure,wrap
from hybrid_launch import plan_for
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np
class Test:
 def predict(self,obs):return None
assert len(list(Path('out/recheck/hybrid/panel-ref/97734').glob('*/robot.npz')))==48
for mode in ['full','yaw']:
 values=[]
 for p in Path('out/recheck/hybrid/panel-ref/97734').glob('*/robot.npz'):
  z=np.load(p)
  q,pos,rot=[np.array(z[k][0],dtype=float) for k in ('q','p','r')]
  o=dict(joint_pos=q,eef_pos=pos,eef_quat=rot)
  ctrl=Dock(Test(),mode)
  for j in range(45):
   a=ctrl.predict(o)
   if a is None:break
   u=a[0,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4.
   B=measure(o)
   shift=Rotation.from_euler('z',B[2]).apply(np.r_[u[:2]*.08,0.])
   T=Rotation.from_euler('z',u[2]*.08)
   b=np.r_[B[:2],0.]
   o.update(eef_pos=T.apply(o['eef_pos']-b)+b+shift,eef_quat=(T*Rotation.from_quat(o['eef_quat'])).as_quat())
  assert ctrl.done and not ctrl.reason and ctrl.ticks<153
  assert abs(ctrl.samples[-1]['deg'])<.64
  if mode=='full':assert ctrl.samples[-1]['mm']<6
  values.append(ctrl.ticks)
 print('PASSED',mode,len(values),min(values),max(values))
s=[dict(x) for x in plan_for('panel-reference')]
for mode in ('dock-full','dock-repeat','dock-yaw'):
 cases=plan_for(mode)
 assert len(cases)==len({v['scene'] for v in cases})==20
 for v in cases:
  assert v.pop('dock')==('yaw' if mode=='dock-yaw' else 'full')
  assert v in s and v['development_group']=='comparison'
  assert v['replicate']==int(mode=='dock-repeat')
ctrl=Dock(Test(),'full')
o['eef_pos'][0,0]+=.05
assert not ctrl.predict(o)[:,16:].any() and ctrl.reason=='bilateral check failed'
print('PASSED mismatched sensors and matched trial plans')
for k in ['dock-check','dock-full','dock-yaw','dock-repeat']:
 print(k,len(plan_for(k)),plan_for(k)[0]['scene'])

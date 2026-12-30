from wipe_next import *
from tray_geometry import transform,arms,Rot
import numpy as np
z=np.load('out/recheck/envelope.npz')
pool=(z['arr_1']==0)
print('median commands in base at low tip',np.median(z['arr_5'][pool],0),'wrist xyz',np.median(z['arr_6'][pool],0),'direction',np.median(z['arr_7'][pool],0))
for p in sorted((W/'assisted').glob('w8-*/summary.json')):
 v=read(p);a=np.load(p.parent/'anchor.npy')
 i=v['cut']//4;zz=np.load(p.parent/'robot.npz');q=zz['q'][i:i+len(a)];g=zz['g'][i:i+len(a),1]
 fk=np.array([transform(x,arms[1]) for x in q])
 cmd=np.load(p.parent/'trace.npz')['cmd'][v['cut']-1::4][:len(q),:]
 c=cmd[:,7:10]
 r=Rot.from_quat(cmd[:,10:14]).as_matrix()[:,:,0]
 delta=fk[:,:3,3]-c
 ix=np.flatnonzero((a[:,8]==1)&(abs(g-g[0])<=.085))
 j=ix[a[ix,4].argmin()]
 print(v['trial'],'largest descent tick',4*j,'lag',delta[j].round(4),'local tip',(c[j]-.21*r[j]).round(4),'wrist',c[j].round(4),'axis',r[j].round(4),'z_global-local',round(float(zz['p'][i+j,1,2]-fk[j,2,3]),4),'blocked',sum(delta[ix,2]>=.02367),len(ix))

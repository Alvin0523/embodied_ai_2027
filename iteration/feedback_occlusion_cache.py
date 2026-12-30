"""Diagnose tray localization and grip occlusion from public sensors in completed previews."""
from feedback_seat_cache import read,video,cv2
from hybrid_drop_cal import visual
import hybrid_drop_cal
from rim_anchor import OtherTray
from g1_world_codec import observe
from feedback_memory_fit import xfeatures
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import numpy as np
D=Path('out/recheck/field')
V=D/'occlusion'
def capture(f):
    dest=V/('-'.join(f.parts[-3:-1])+'.npz')
    if dest.exists():return
    s=read(f)
    if not s.get('carry') or not s.get('verified_lift') or s.get('premature') or s.get('assisted'):return
    m=read(D/'memory-v1.json')
    a=np.load(f.with_name('trace.npz'))['cmd']
    z=dict(np.load(f.with_name('robot.npz')))
    lo=s['carry']+s.get('dock_ticks',0)
    hi=min(len(z['q'])*4,(s.get('release') or min(lo+720,len(a)-4))+4)
    if hi<lo+16:return
    g=np.flatnonzero((a[:lo,15]<0)&np.r_[True,a[:lo-1,15]>=0])[-1]
    j=(g+m['grasp_sample'])//4
    p=z['p'][:,1]
    rot=R.from_quat(z['r'][:,1]).as_matrix()*[1.,-1.,-1.]
    _,B=observe(z['q'],z['p'],z['r'])
    c=video(f.parent,lo,'first_person')
    origin=np.load('out/finish/rim-fit.npz')['offset']
    rows=[]
    try:
        for t in range(lo,hi):
            if not c.grab():break
            if (t-lo)%8:continue
            k=t//4
            frame=cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB)
            top=cv2.resize(frame,(640,480),interpolation=cv2.INTER_AREA)
            x=visual(z['q'][k],top,B[k])
            g=z['g'][k,1]
            old=p[k]+rot[k]@origin
            feat=xfeatures(p[j],rot[j],rot[k],g,np.array(m['mu']))
            new=p[k]+rot[k]@(feat@np.array(m['W'])+[-.26,0,0])
            rows.append(np.r_[t,g,x,old,new,p[k]])
    finally:c.release()
    if not rows:return
    a=np.array(rows)
    print(f.parts[-3:-1],s['scene'],s['verified_pack'],len(rows),np.sum(a[:,11]>.54),np.sum(a[:,12]>0),
          a[-1,13:19].round(3),flush=True)
    np.savez(dest,data=rows,scene=s['scene'],verified=s['verified_pack'],release=s.get('release') or -1)
if __name__=='__main__':
    cv2.setNumThreads(1)
    hybrid_drop_cal.other=OtherTray()
    V.mkdir(exist_ok=True)
    h=Path('out/recheck/hybrid')
    for name in ['field-left','mix-*','gain-*','rail-*','seat-*','panel-*','dock-*']:
        for f in sorted(h.glob(name+'/*/*/summary.json')):capture(f)

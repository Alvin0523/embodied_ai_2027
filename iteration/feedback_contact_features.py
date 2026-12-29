"""Observation-only windows for measuring risk of a false near-wall touch."""
import numpy as np
from scipy.spatial.transform import Rotation
def row(t,center,pos,quat,q,s):
    if not (s.get("aligned") and s.get("fresh") and s.get("state")=="held"
            and s.get('detection') is not None and int(s['tick'])==t):return
    R=Rotation.from_quat(quat).as_matrix()
    tip=pos-.21*R[:,0]-center
    heading=np.arctan2(R[1,1],R[0,1])
    return np.r_[tip,R[0:2,0],heading,s['angle'],s['detection'][:3],q[[54,60,62,64]]].astype(float)
KEYS=('tip_x','tip_y','tip_z','shaft_x','shaft_y','heading','grip','mark_u','mark_v','mark_area','arm2','arm5','arm6','arm7')
def describe(samples):
    # One free-space measurement, three approach views, ten sustained checks.
    a=np.array(samples)
    if a.shape!=(14,len(KEYS)) or not np.isfinite(a).all():raise ValueError('invalid contact history')
    pre=a[0]
    close=a[1:4].mean(0)
    hold=a[4:]
    mid=hold[-4:].mean(0)
    end=hold[-1]
    fields={}
    for key,v in [('free',pre),('approach',close),('support',mid),
                  ('change',mid-close),('load',mid-pre),('range',np.ptp(hold,axis=0))]:
        for k,x in zip(KEYS,v):fields[key+'_'+k]=float(x)
    fields['support_drift']=float(np.linalg.norm(end[:3]-hold[0,:3]))
    fields['image_motion']=float(np.linalg.norm(mid[7:9]-close[7:9]))
    return fields

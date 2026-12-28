"""Posthoc train and assisted wrist-relative sponge slip. Inference never imports this."""
from generalist_audit_sponge import np,Rotation,pose,runs,read,write,D,BASE,npz
from generalist_codec_late import (ORIGIN,INNER,HALF,PLANES,LATE,raw,index,load,speed,extent,separation,first)
from generalist_demo_late_targets import fingers
import torch
def calc(q,w,rot,obj,held,contact=None):
    sponge=obj[:,:3]-ORIGIN;r=Rotation.from_quat(obj[:,3:])
    lo,top=extent(sponge,r.as_matrix(),HALF)
    gap=INNER[1]-top[:,0]
    inner=np.stack([lo[:,0]-INNER[0],gap,lo[:,1]-INNER[2],INNER[3]-top[:,1],lo[:,2]-INNER[4]],1)
    below=(inner.min(1)>=-.015)&(top[:,2]<PLANES[5]-.025)
    wall=held&below&(abs(gap)<=.006)
    start=first(wall,25)
    if start<0:return None
    end=first((np.arange(len(q))>start)&~held,5)
    if end<0:end=len(q)
    j=np.arange(start,min(start+275,end))
    parallel=np.linalg.norm(np.diff(sponge[:,1:],axis=0),axis=1)
    loc=rot.inv().apply(obj[:,:3]-w)
    angle=rot.inv()*r
    drift=np.linalg.norm(loc-loc[start],axis=1)*1000
    twist=np.rad2deg((angle[start].inv()*angle).magnitude())
    rate=np.linalg.norm(speed(sponge)[:,1:],axis=1)
    active=wall&(rate>.04)
    signed_travel=np.diff(w[:,0],axis=0)
    def interval(t):
        ii=j[:t]
        if not len(ii):return {}
        k=ii[wall[ii]]
        a=ii[:-1]
        both=wall[a]&wall[a+1]
        return dict(n=int(len(ii)),held_wall=int(len(k)),mobile_ticks=int(active[ii].sum()),
            mm=float(parallel[a][both].sum()*1000),max_drift=float(drift[k].max()),
            max_rotation_degrees=float(twist[k].max()),peak_angle=float(q[k,69].max()),
            grip_span=float(np.ptp(q[k,69])),x_push_mm=float((w[k,0]-w[start,0]).max()*1.e3),
            total_push_mm=float(np.clip(signed_travel[a][both],0,None).sum()*1.e3),
            grip_early=float(q[start,69]),normal_wrist_mm=float(np.ptp(w[k,0])*1.e3),
            wrist_relative_mm=float(np.linalg.norm(loc[k]-loc[k[:1]],axis=1).mean()*1000))
    return dict(start=start,end=end,duration=end-start,windows={str(t):interval(t)for t in [50,100,200,265]},
        initial_drift_10mm=first((np.arange(len(q))>=start)&(np.arange(len(q))<end)&(drift>.010*1000),3),
        active_slide_ticks=int(active[j].sum()),
        sensor_ticks=int(contact[j][wall[j]].sum()) if contact is not None else None)
def example():
    p=BASE/'night-generalist-handoff-v6-2000/95772/0'
    d=npz(p,'physical')
    R=Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    q,w,o=d['joint_pos'],d['eef_pos'],d['rigid_object/spongebody/root_pose']
    c,U,h=fingers(q,w,R@np.diag([1.,-1.,-1.]))
    sep=separation(o[:,:3],Rotation.from_quat(o[:,3:]).as_matrix(),HALF,c[:,1],U[:,1],h[1])
    g=q[:,69]
    ok=(sep.max(1)<=.006)&(g>.4)&(g<1.665)&np.r_[True,d['issued'][:,15]<0]
    return calc(q,w[:,1],Rotation.from_matrix(R[:,1]),o,ok,d['pair_contact'])
def main():
    torch.set_num_threads(1)
    actual=example()
    print(actual,flush=True)
    rows=[]
    for item in index():
        e=item['episode']
        assert item['split']=='train'
        data=load(LATE/'train'/f'{e:03}.pt')
        a,q,w,rot,b,o,lid=raw(item)
        r=calc(q,w[:,1],Rotation.from_matrix(rot[:,1]),o[:,1],data['held'][:,1].numpy())
        if r is not None:rows.append(dict(episode=e,**r))
    dist={}
    for t in ('50','100','200','265'):
        # Compare equal-clock horizons on sustained trajectories; the assisted
        # probe loses support at 265 ticks. Report duration censoring explicitly.
        vals=[r['windows'][t]for r in rows if r['duration']>=int(t)]
        if not vals:continue
        tab={k:np.round(np.percentile([v[k]for v in vals],[10,50,90,95,99]),2).tolist()for k in vals[0]}
        dist[t]=dict(n=len(vals),quantiles=tab)
        print(t,len(vals),{k:v for k,v in tab.items()if k in ('mm','max_drift','max_rotation_degrees','grip_span','x_push_mm','normal_wrist_mm')})
    write('sponge-slip.json',dict(note='Only 216 measured training bouts eligible. Require 25 consecutive ticks held near x+ wall within 6 mm using the same geometry for both cohorts. Compare trajectory after that onset until first five-tick loss of held proxy. Training held additionally requires observed co-motion. Conditioning on retained control is descriptive. Contact forces unknown. Angles are full SO(3) wrist-relative rotation magnitudes. Percentiles 10, 50, 90, 95, 99.',source='95772/0',eligible=len(rows),probe=actual,train=dist,rows=rows))
if __name__=='__main__':main()


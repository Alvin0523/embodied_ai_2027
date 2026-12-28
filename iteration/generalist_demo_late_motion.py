"""Measurements after completed tests. No launch, actor or simulator API."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_wire import ROOT,PROJECT,TRACK,emit,sha
from generalist_demo_late_report import OUT
from generalist_demo_late_prepare import SOURCES
from generalist_demo_late_audit import span

def ranges(a):
    starts=np.flatnonzero(np.diff(np.r_[False,a,False].astype(np.int8))).reshape(-1,2)
    return [(int(i),int(j)) for i,j in starts]
def base(u):
    a,b,c,d=u[:,16:20].T
    return np.stack((a+b+c+d,-a+b+c-d,np.zeros(len(u))),1)/4
def vec(a):return (np.asarray(a,dtype=float)*1e3).round(2)
def norm(a):return float(np.linalg.norm(a))
def mm(a):return round(norm(a)*1e3,3)
def first(mask):
    i=np.flatnonzero(mask)
    return int(i[0]) if len(i) else None
def physical(f):
    z=json.loads((f/'summary.json').read_text())
    assert z['assisted'] and not z['official'] and z['issued_equals_prefix'] and z['readback']['passed']
    assert sha(f/'physical.npz')==z['hashes']['physical.npz']
    with np.load(f/'physical.npz',allow_pickle=False) as data:d=dict(data)
    changes={k:d[k] for k in d if k.startswith(('articulation/','rigid_object/'))}
    fields={k:d[k] for k in ('eef_pos','eef_quat','issued','gripper_pos','pair_contact')}
    return z,dict(changes,**fields)
def recorded(z):
    sys.path.append(str(TRACK/'.venv/lib/python3.12/site-packages'))
    import h5py
    split,_,path=SOURCES[z['episode']]
    assert z['split']==split
    with h5py.File(PROJECT/path,'r') as h:
        d=h['data/demo_0'];s=d['states'];o=d['obs'];t=z['start'];end=min(t+z['steps'],len(o['joint_pos'])-1)
        m={}
        for key in ('articulation/robot/root_pose','articulation/Chamber001_01/joint_position',
                    'articulation/Chamber001_01/joint_velocity','rigid_object/spongebody/root_pose'):
            m[key]=s[key][t-1:end]
        m.update(eef_pos=o['eef_pos'][t:end+1],eef_quat=o['eef_quat'][t:end+1],
                 gripper_pos=s['articulation/robot/joint_position'][t-1:end][:,[65,69]],
                 issued=d['actions'][t:end])
        target=s['rigid_object/Chamber002/root_pose'][25,:3]
    return m,target
def lid(d,n=65):
    x=d['articulation/robot/root_pose'][:n+1]
    w=d['eef_pos'][:n+1,0]
    r=Rotation.from_quat(x[:,3:])
    pos=r.inv().apply(w-x[:,:3])
    cmd=d['issued'][:n];speed=base(cmd)
    vel=r[:-1].apply(speed)
    dx=np.diff(x[:,:2],axis=0)
    miss=vel[:,:2]/50-dx
    gap=np.linalg.norm(cmd[:,:3]-pos[:-1],axis=1)
    angle=d['articulation/Chamber001_01/joint_position'][:,0]
    rate=d['articulation/Chamber001_01/joint_velocity'][:,0]
    closed=(abs(angle[1:])<.008)&(abs(rate[1:])<.1)
    return dict(base_displacement_mm=vec(x[-1,:2]-x[0,:2]),left_displacement_mm=vec(w[-1]-w[0]),
        path_mm=float(np.linalg.norm(dx,axis=1).sum()*1e3),max_vx=float(speed[:,0].max()),min_vy=float(speed[:,1].min()),
        base_mean_step_err_mm=float(1e3*np.linalg.norm(miss,axis=1).mean()),
        mean_left_target_gap_mm=float(gap.mean()*1e3),
        left_open_fraction=float((cmd[:,14]>=0).mean()),right_open_fraction=float((cmd[:,15]>=0).mean()),
        hinge_change_deg=float(np.rad2deg(np.ptp(angle))),still_shut=span(closed))
def lid_gap(a,b):
    res=[]
    for t in (0,10,16,24,32,50,65,80,120):
        def measured(d):
            body=d['articulation/robot/root_pose'][t]
            w=d['eef_pos'][t,0]
            r=Rotation.from_quat(body[3:])
            return body[:3],w,r.inv().apply(w-body[:3]),d['issued'][t,:3]
        base_gap,world_gap,local_gap,command_gap=[mm(x-y) for x,y in zip(measured(a),measured(b))]
        res.append(dict(tick=t,base_translation_mm=base_gap,world_left_mm=world_gap,
            local_left_mm=local_gap,commanded_local_left_mm=command_gap))
    return res

def transport(d,target):
    obj=d['rigid_object/spongebody/root_pose'][:,:3]
    cmd=np.r_[True,d['issued'][:,15]<0]
    right=d['eef_pos'][:,1];rot=Rotation.from_quat(d['eef_quat'][:,1])
    offset=rot.inv().apply(obj-right)
    g=d['gripper_pos'][:,1]
    rel=obj-target;h=rel[:,2]+.183
    near=np.linalg.norm(rel[:,:2],axis=1)
    inside=(abs(rel[:,0])<=.354)&(abs(rel[:,1])<=.357)&(h>=-.01)&(h<=.30)
    start=first(inside)
    # Geometric summary near the raised centre, independent of the five face checks.
    center=inside&(near<.125)&(abs(obj[:,2]-.999)<.025)
    initial_height=float(obj[0,2])
    grip_intervals=[]
    for i,j in ranges(cmd):
        idx=np.arange(i,j);link=idx[(g[idx]>=.85)&(g[idx]<=1.67)]
        if not len(link):continue
        k=int(link[0]);end=int(link[-1])
        motion=obj[k:end+1];alignment=offset[k:end+1]
        attached=motion[:,2]-motion[0,2]
        contact=d.get('pair_contact')
        grip_intervals.append(dict(start=i,end=j-1,measured_first=k,measured_last=end,
          measured_grip_max_rad=round(float(g[idx].max()),4),nearest_center_mm=round(float(near[idx].min()*1e3),1),
          peak_height_delta_mm=round(float(attached.max()*1e3),1),world_range_mm=vec(np.ptp(motion,axis=0)),
          wrist_offset_range_mm=vec(np.ptp(alignment,axis=0)),
          separated_ticks=None if contact is None else int((contact[k:end+1]==0).sum())))
    check=[]
    if start is not None:
        for at in (0,50,100,125,150,175,200):
            k=start+at
            if k>=len(obj):break
            check.append(dict(after_entry_s=at/50,tick=k,xyz_mm=vec(obj[k]),center_mm=round(float(near[k]*1e3),1),
              measured_grip=round(float(g[k]),3),close=bool(cmd[k]),wrist_offset_mm=vec(offset[k])))
    return dict(first_entry=start,interior=span(inside[1:]),near_raised_center=span(center[1:]),
        height_at_start_mm=initial_height*1e3,grips=grip_intervals,entry_samples=check,
        first_open_tick=first(~cmd),pair_spans=ranges(d['pair_contact']==1) if 'pair_contact' in d else None)

def compare(job,study):
    folder=ROOT.parent/study/job
    out=OUT/job;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(folder.glob('*/summary.json')):
        z,d=physical(path.parent);ref,target=recorded(z)
        row=dict(index=int(path.parent.name),**{k:z[k] for k in ('split','episode','start','probe','variant','steps','handoff')})
        assert np.linalg.norm(d['eef_pos'][0]-ref['eef_pos'][0])<2e-4
        if z['probe']=='closure':
            row.update(first_65_policy=lid(d),first_65_expert=lid(ref),errors=lid_gap(d,ref))
            e=row['errors'][6]
            print('closure',row['index'],z['variant'],'base path mm',round(row['first_65_policy']['path_mm']),round(row['first_65_expert']['path_mm']),
                'left world gap mm',round(e['world_left_mm']),'closed seated',row['handoff']['closure_while_seated'])
        else:
            row.update(policy=transport(d,target),expert=transport(ref,target))
            m=row['handoff'];contacts=m['contact']
            print('carry',row['index'],z['variant'],'ambiguous',m['early_restoration_ambiguity'],
                'entry',row['policy']['first_entry'],'near center',row['policy']['near_raised_center']['longest_ticks'],
                'first release',row['policy']['first_open_tick'],'longest held contacts',
                {k:v['in_grip']['longest_ticks'] for k,v in contacts.items()})
        rows.append(row)
        emit(out/f"{row['index']}-motion.json",row)
    emit(out/'handoff-motion.json',rows)
if __name__=='__main__':compare(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'night-generalist-handoff-v4')


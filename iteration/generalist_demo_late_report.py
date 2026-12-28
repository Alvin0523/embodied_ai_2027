"""Posthoc measurements only. Reads completed physical data, has no control connection."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_audit import span
from generalist_demo_late_wire import ROOT,emit,sha

OUT=ROOT.parent/'generalist-demo'/'late'
PROTOCOL=dict(physical_only='Checks from one restored state, not an end-to-end result.',
    lift='Object centre at least 10 mm above its initial height.',
    grip='Right-command close, measured joint 0.5 to 1.67 rad and object centre within 100 mm transverse of the tool axis, 200 to 350 mm in front of the wrist.',
    retention='All 25 consecutive ticks elevated and in grip, centre in the wrist frame moves at most 15 mm from the window start. Both centre and wrist translate at least 10 mm in the same window. This is evidence of carried motion, not a finger contact sensor.',
    contact='Positive sponge-to-chamber pair sensor in the interior of the cavity. Nearest face is geometric. Contact alone is not proof of grasp.',
    placement='After a carried lift, part centre within 50 mm of pre-extraction rest position, commanded open, measured finger angle below 0.1 rad, speed under 50 mm/s for at least 1 s.',
    closure='Starting above 0.6 rad absolute, ending within 0.008 rad and absolute angular speed below 0.1 rad/s continuously for at least 1 s.')
def carry(d,key,rest_height=None):
    obj=d[f'rigid_object/{key}/root_pose']
    xyz=obj[1:,:3];z=xyz[:,2]-(obj[0,2] if rest_height is None else rest_height)
    e=d['eef_pos'][1:,1]
    local=Rotation.from_quat(d['eef_quat'][1:,1]).inv().apply(xyz-e)
    grip=d['gripper_pos'][1:,1]
    closed=d['issued'][:,15]<0
    within=(local[:,0]>=-.35)&(local[:,0]<=-.20)&(np.linalg.norm(local[:,1:],axis=1)<.1)
    loaded=closed&(grip>=.5)&(grip<=1.67)&within
    elevated=(z>=.01)
    stable=np.zeros(len(xyz),bool)
    for a in np.where(np.convolve((elevated&loaded).astype('i'),np.ones(25,'i'),'valid')==25)[0]:
        window=slice(a,a+25)
        drift=np.linalg.norm(local[window]-local[a],axis=1)
        obj_move=np.linalg.norm(xyz[window]-xyz[a],axis=1)
        ee_move=np.linalg.norm(e[window]-e[a],axis=1)
        if max(drift)<=.015 and max(obj_move)>=.01 and max(ee_move)>=.01:stable[window]=True
    at=np.flatnonzero(closed)
    return stable,loaded,dict(peak_mm=round(float(z.max()*1e3),2),elevated=span(elevated),grasp_envelope=span(loaded),
        moving_together=span(stable),max_held_mm=round(float(z[stable].max()*1e3),2) if stable.any() else None,
        wrist_relative_at_first_close_mm=(local[at[0]]*1e3).round(2) if len(at) else None,
        wrist_relative_at_last_tick_mm=(local[-1]*1e3).round(2),
        endpoint_displacement_mm=round(float(np.linalg.norm(xyz[-1]-obj[0,:3])*1e3),2))
def measures(d,ref,sponge_rest=None):
    s,loaded,sp=carry(d,'spongebody',sponge_rest)
    p,_,part=carry(d,'Chamber002_01')
    contact=d['pair_contact'][1:]
    xyz=d['rigid_object/spongebody/root_pose'][1:,:3]
    x,y,z=(xyz-ref).T
    h=z+.183
    dist=np.stack([x+.344,.344-x,y+.347,.347-y,h],axis=-1)
    nearest=np.argmin(dist,axis=1)
    inside=(dist.min(1)>=-.01)&(h<=.30)
    touch=inside&(contact==1)&(dist.min(1)<=.08)
    faces={}
    if (contact>=0).all():
        for i,name in enumerate(('x-','x+','y-','y+','floor')):
            hit=touch&(nearest==i)
            faces[name]=dict(sensor=span(hit),in_grip=span(loaded&hit),moving_together=span(s&hit))
    position=d['rigid_object/Chamber002_01/root_pose'][1:,:3]
    speed=np.linalg.norm(d['rigid_object/Chamber002_01/root_velocity'][1:,:3],axis=1)
    error=np.linalg.norm(position-ref,axis=1)
    released=(d['issued'][:,15]>=0)&(d['gripper_pos'][1:,1]<.1)
    seated=span((error<=.05)&(speed<.05)&released&np.maximum.accumulate(p))
    hinge=d['articulation/Chamber001_01/joint_position'][:,0]
    rate=d['articulation/Chamber001_01/joint_velocity'][1:,0]
    shut=span((abs(hinge[1:])<.008)&(abs(rate)<.1))
    cmd=d['issued'][:,15]<0
    down,up=np.flatnonzero(np.diff(np.r_[False,cmd,False].astype('i'))).reshape(-1,2).T
    return dict(sponge=sp,replacement=part,interior=span(inside),contact=faces,
       placed=seated['end_ticks']>=50,settled_seated=seated,
       replacement_error_mm=round(float(error[-1]*1e3),2),
       hinge_degrees=[round(float(np.rad2deg(v)),2) for v in (hinge[0],hinge[-1])],
       closed=abs(float(hinge[0]))>.6 and shut['end_ticks']>=50,still_shut=shut,
       close_starts=(down+1).tolist(),close_durations=(up-down).tolist())
def analyze(folder):
    row=json.loads((folder/'summary.json').read_text())
    assert row['assisted'] and not row['official'] and row['readback']['passed'] and row['issued_equals_prefix']
    assert row['hashes']['physical.npz']==sha(folder/'physical.npz')
    with np.load(folder/'physical.npz',allow_pickle=False) as f:d=dict(f)
    ref=np.array(row['physical']['replacement_target_xyz'])
    post=measures(d,ref)
    for k,v in post['contact'].items():assert v['sensor']==row['physical']['sensor_contact_nearest_face'][k]
    return dict(**{k:row[k] for k in ('variant','episode','start','probe','split','steps','assisted','official')},
       job=folder.parent.name,index=folder.name,physical_sha256=row['hashes']['physical.npz'],**post)
def main(job):
    dst=OUT/job;dst.mkdir(parents=True,exist_ok=True)
    emit(dst/'protocol.json',PROTOCOL)
    all_rows=[]
    for f in sorted((ROOT/job).glob('*/summary.json')):
        result=analyze(f.parent);all_rows.append(result)
        emit(dst/(f.parent.name+'.json'),result)
        print(f.parent.name,result['probe'],result['variant'],'sponge',result['sponge']['peak_mm'],result['sponge']['moving_together'],
            'replacement',result['replacement']['peak_mm'],result['replacement']['moving_together'],'placed',result['placed'],
            'closed',result['closed'],'commanded',result['close_durations'][:10],flush=True)
    emit(dst/'results.json',all_rows)
if __name__=='__main__':main(sys.argv[1])


"""Saved-sensor gate replay plus an ideal kinematic smoke test, no simulator."""
import numpy as np
from unittest.mock import patch
import json
from evening_install import plan,Placement,source,BASE,rot,support,LIMIT
from frontier_replace import select,measured
from intent_replace_cache import images,CAM
from intent_replace_install import sensor


def replay(index):
    # The old log stores world tip height, not FK. Estimate base Z using the
    # recorded old-grip world anchor and the matching archived prefix FK.
    p=BASE.parent/'intent-install/93293'/str(index)
    profile=json.loads((p.parent.parent/'profile.json').read_text())
    rows=json.loads((p/'control.json').read_text())
    cmd=np.load(p/'trace.npz')['cmd']
    folder,r,_=select(0)
    with np.load(folder/'robot.npz') as z:
        i=r['grasp_tick']//4
        obs=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
    _,_,origin=measured(obs)
    stop=[]
    for offset in (-.005,0.,.005):
        peak=0.
        last=None
        votes=0
        for entry in rows:
            tip=np.array(entry['tip'])
            peak=max(peak,tip[2])
            t=entry['tick']
            prev=cmd[t-1]
            lag=tip[2]-origin[2]-offset-(prev[9]-.21*rot(prev)[2,0])
            args=(profile,tip,last,np.array(entry['d']),peak,lag,entry['grip'])
            yes=entry['stage']=='lower' and support(*args)
            votes=votes+1 if yes else 0
            last=tip
            if votes>=2:
                assert not support(*args[:-1],1.666)
                assert not support(*args[:-2],0.,entry['grip'])
                assert not support(*args[:3],np.array([.1,.1,.0]),*args[4:])
                stop.append(t)
                break
    print('near-support replay',index,stop)
    assert len(stop)==3 and max(stop)<3416


def test(spec,fault='none'):
    src,a,edges=source(spec)
    m=Placement(spec,a,edges)
    folder,_,_=select(spec['grip'])
    with np.load(folder/'robot.npz') as z:
        i=edges[0]//4
        old_obs=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
    first=sensor(old_obs)[0]
    _,base,origin=measured(old_obs)
    anchor=a[edges[1]]
    local=anchor[7:10]-.21*rot(anchor)[:,0]
    origin=first-base@np.r_[local[:2]+[.236,.516],((first-origin)@base)[2]]
    camera=images(next(src.rglob(CAM+'.mp4')),edges[1]+np.array([-8,-4,0]),50)
    with patch('intent_replace_install.sensor',lambda obs:obs['sample']), \
         patch('evening_install.measured',lambda obs:(obs['hand'],base,origin)):
        for t in range(0,len(a)+LIMIT,4):
            obs={}
            if t==edges[0]:
                obs['sample']=sensor(old_obs)
            if edges[1]-8<=t<=edges[1]:
                obs[CAM]=np.repeat(camera[(t-edges[1]+8)//4,:,:,None],3,axis=2)
                obs['joint_pos']=old_obs['joint_pos']
            if t>=edges[1]:
                last=m.cmd[-1][-1]
                u,v=last[16:18]
                origin+=base@np.array([(u+v)/2,(v-u)/2,0.])*.08
                hand=np.eye(4)
                hand[:3,:3]=rot(last)
                hand[:3,3]=last[7:10]
                tip=origin+base@(last[7:10]-.21*rot(last)[:,0])
                grip=1.59 if last[15]<0 else 0.
                if m.stage in ('lower','open','retreat') and fault!='nominal':
                    wall=m.old[2]+.058
                    if tip[2]<wall:
                        hand[2,3]+=wall-tip[2]
                        tip[2]=wall
                if fault=='lost' and t>=len(a)+100:
                    grip=0.
                if fault=='held_closed' and m.release:
                    grip=1.599
                if fault=='no_clearance' and t>=len(a):
                    tip[2]=m.start[2]+.14
                obs.update(hand=hand,sample=(tip,base,grip))
            y=m.predict(obs)
            if t<len(a):
                assert np.array_equal(y,a[t:t+4])
            if m.failure:break
    assert all(v['visual_class']=='replacement' for v in m.visual)
    if fault in ('none','nominal'):
        assert m.stage=='retreat' and m.arrival<m.release<m.unloaded<m.exit_tick<len(a)+LIMIT-51
        assert m.release_reason==('supported' if fault=='none' else 'nominal')
    elif fault=='no_clearance':
        assert m.release is None and m.arrival is None
        assert np.max(np.abs(np.concatenate(m.cmd)[len(a):,16:]))==0.
    elif fault=='held_closed':
        assert m.stage=='open' and m.unloaded is None and m.exit_tick is None
    else:
        assert m.failure and m.release is None
    print(spec['scene'],spec['tilt'],fault,m.failure or m.stage,m.release,m.exit_tick,flush=True)


if __name__=='__main__':
    for j in range(2):replay(j)
    for spec in plan():test(spec)
    for name in ('nominal','lost','held_closed','no_clearance'):test(plan()[2],name)

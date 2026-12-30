"""Replay camera identity and controller continuity against an ideal kinematic stub.

The stub cannot validate contact physics. Prefix identity and visual classes
use the original recorded camera. Suffix FK follows the commands exactly.
"""
import numpy as np
from unittest.mock import patch

from frontier_replace import select,measured
from intent_replace_cache import images
from intent_replace_install import source,SRC,CAM,Install,rot,LIMIT,sensor


def test(index,fault='none'):
    _,a,edges=source()
    m=Install(index,a,edges)
    folder,_,_=select(0)
    with np.load(folder/'robot.npz') as z:
        i=edges[0]//4
        old_obs=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
    first=sensor(old_obs)[0]
    _,base,origin=measured(old_obs)
    # The commanded hand in the moving synthetic base, with a known return gap.
    anchor=a[edges[1]]
    local=anchor[7:10]-.21*rot(anchor)[:,0]
    origin=first-base@np.r_[local[:2]+[.236,.516],((first-origin)@base)[2]]
    camera=images(next(SRC.rglob(CAM+'.mp4')),edges[1]+np.array([-8,-4,0]),50)
    with patch('intent_replace_install.sensor',lambda obs:obs['sample']):
        for t in range(0,len(a)+LIMIT,4):
            obs={}
            if t==edges[0]:
                obs['sample']=sensor(old_obs)
            if edges[1]-8<=t<=edges[1]:
                # Task identity depends on the actual image alone. Prior pilots
                # lack joints here, so no position accuracy is evaluated.
                obs[CAM]=np.repeat(camera[(t-edges[1]+8)//4,:,:,None],3,axis=2)
                obs['joint_pos']=old_obs['joint_pos']
            if t>=edges[1]:
                last=m.cmd[-1][-1]
                u,v=last[16:18]
                origin+=base@np.array([(u+v)/2,(v-u)/2,0.])*.08
                tip=origin+base@(last[7:10]-.21*rot(last)[:,0])
                g=1.59 if last[15]<0 else 0.
                if fault=='lost' and t>=len(a)+100:
                    g=0.
                if fault=='bad_prefix' and t<len(a):
                    g=0.
                if fault=='no_clearance' and t>=len(a):
                    tip[2]=m.start[2]+.14
                obs['sample']=tip,base,g
            y=m.predict(obs)
            if t<len(a):
                assert np.array_equal(y,a[t:t+4])
            if m.failure:break
    assert [v['visual_class'] for v in m.visual]==['replacement']*3
    if fault=='none':
        assert m.stage=='retreat' and m.arrival<m.release<len(a)+LIMIT-51
        print('ideal approach',index,'arrival',m.arrival,'release',m.release)
    elif fault=='no_clearance':
        assert m.release is None and m.arrival is None
        assert np.max(np.abs(np.concatenate(m.cmd)[len(a):,16:]))==0.
    else:
        assert m.failure and m.release is None
    print(index,fault,m.failure or m.stage,flush=True)


if __name__=='__main__':
    for i in range(2):
        for f in ('none','lost','bad_prefix','no_clearance'):
            test(i,f)

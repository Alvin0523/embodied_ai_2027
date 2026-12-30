"""No simulator. Validate against saved commands, actual hand sensors and fault stubs."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from frontier_replace import select,measured
from intent_replace_cache import images,CAM
from intent_replace_install import sensor,rot
from night_install import (ROOT,Corrected,fixture,plan,LAG_LIMIT,COMMAND_LIMIT,
                           MAX_CORRECTION,evidence)


def previous(i):
    # Independently recover the previously recorded outcomes with the new
    # post-run checks. A copied meter or fabricated load is never needed.
    src=ROOT.parent/'evening/install/93712'/str(i)
    r=json.loads((src/'summary.json').read_text())
    c=json.loads((src/'control.json').read_text())
    a=np.load(src/'trace.npz')['cmd']
    t=r['release']
    m=SimpleNamespace(close=r['meter_start'],prefix=a[:r['cut']],cmd=[a],log=c,held=r['hold_count'],
        release=t,release_reason=r['release_reason'],visual=r['visual'],unloaded=r['unloaded'],
        exit_tick=r['exit_tick'],held_at_cut=True,failure=r['failure'],hold_evidence=[],
        contacts=[],shift=np.zeros(3),arrival=r['arrival'])
    for row in c:
        row['tracking']=0.
    if t:
        m.released_tip=np.asarray(c[(t-r['cut'])//4]['tip'])
    recovered=evidence(m,r['source'],src,r['steps'])
    assert recovered['physical_placement']==r['physical_placement']
    if recovered['physical_placement']:
        m.exit_tick=None
        assert not evidence(m,r['source'],src,r['steps'])['physical_placement']
    tip=a[:,7:10]-.21*Rot.from_quat(a[:,10:14]).as_matrix()[:,:,0]
    req=max(abs(row['lag']-tip[j,2]+tip[j-1,2]) for row in c for j in [row['tick']])
    sensed=max(abs(row['lag']) for row in c)
    assert bool(sensed>LAG_LIMIT or req>COMMAND_LIMIT)==(i==5)
    return dict(index=i,settled=recovered['physical_placement'],measured_mm=round(1000*sensed,2),
                requested_mm=round(1000*req,2))


def case(spec,fault='none'):
    src,a,edges=fixture(spec)
    m=Corrected(a,edges,spec['tilt'],spec['spin'],spec['reference'])
    folder,_,_=select(spec['grip'])
    with np.load(folder/'robot.npz') as z:
        q,g,p,r=[z[k] for k in ('q','g','p','r')]
    def old(t):
        i=t//4
        return dict(joint_pos=q[i],gripper_pos=g[i],eef_pos=p[i],eef_quat=r[i])
    first=sensor(old(edges[0]))[0]
    _,base,origin=measured(old(edges[0]))
    camera=images(next(src.rglob(CAM+'.mp4')),edges[1]+np.array([-8,-4,0]),50)
    anchor=a[edges[1]]
    local=anchor[7:10]-.21*rot(anchor)[:,0]
    origin=first-base@np.r_[local[:2]+[.236,.516],((first-origin)@base)[2]]
    # Replay public old-contact observations verbatim. There are no stored
    # new-grip joints, so only use the real camera for its independent class.
    for t in range(0,edges[1],4):
        obs=old(min(t,edges[0]+320))
        if edges[1]-8<=t:
            obs[CAM]=np.repeat(camera[(t-edges[1]+8)//4,:,:,None],3,axis=2)
        m.predict(obs)
    assert m.proposed is not None and 0<np.linalg.norm(m.proposed)<=MAX_CORRECTION+1e-7
    assert np.linalg.norm(m.shift)==0 if spec['reference']=='first' else np.array_equal(m.shift,m.proposed)
    assert m.shift[2]==0.
    with patch('intent_replace_install.sensor',lambda obs:obs['sample']), \
         patch('night_install.sensor',lambda obs:obs['sample']), \
         patch('evening_install.measured',lambda obs:(obs['hand'],base,origin)), \
         patch('night_install.measured',lambda obs:(obs['hand'],base,origin)):
        for t in range(edges[1],len(a)+spec['steps'],4):
            last=m.cmd[-1][-1]
            u,v=last[16:18]
            origin+=base@np.array([(u+v)/2,(v-u)/2,0.])*.08
            hand=np.eye(4)
            hand[:3,:3]=rot(last)
            hand[:3,3]=last[7:10]
            tip=origin+base@(last[7:10]-.21*rot(last)[:,0])
            grip=1.59 if last[15]<0 else 0.
            if m.stage in ('lower','open','retreat') and fault!='unsupported':
                wall=m.old[2]+.058
                if tip[2]<wall:
                    hand[2,3]+=wall-tip[2]
                    tip[2]=wall
            if t>=len(a)+60:
                if fault=='lost':
                    grip=.15
                if fault=='z_lag':
                    hand[2,3]-=.16
                if fault=='lateral_lag':
                    hand[0,3]-=.17
                if fault=='re_raise' and m.stage=='lower':
                    tip[0]+=.20
                if fault=='stuck' and m.release:
                    grip=1.599
            obs=dict(sample=(tip,base,grip),hand=hand)
            if t==edges[1]:
                obs[CAM]=np.repeat(camera[2,:,:,None],3,axis=2)
                obs['joint_pos']=q[edges[0]//4]
            action=m.predict(obs)
            if m.failure:
                assert np.all(action[:,16:]==0.) and (action[:,15]<0).all()
                break
    assert all(v['visual_class']=='replacement' for v in m.visual)
    assert np.array_equal(np.concatenate(m.cmd)[:len(a)],a)
    if fault=='none':
        assert m.stage=='retreat' and m.arrival<m.release<m.unloaded<m.exit_tick<len(a)+spec['steps']-51
        assert m.release_reason=='supported'
    elif fault=='stuck':
        assert m.release and m.exit_tick is None and m.unloaded is None
    else:
        assert m.failure and m.release is None
    result=dict(scene=spec['scene'],reference=m.reference,tilt=spec['tilt'],
       shift_mm=np.round(1000*m.shift,2).tolist(),fault=fault,status=m.failure or m.stage)
    print(result,flush=True)
    return result


def check():
    old=[previous(i) for i in range(6)]
    cases=[case(s) for s in plan()]
    checks=[case(plan()[-1],name) for name in
            ('lost','z_lag','lateral_lag','re_raise','unsupported','stuck')]
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'preflight.json').write_text(json.dumps(dict(archived=old,ideal=cases,faults=checks,
        caveat='Sensor replay and ideal tracking only. Physical outcomes require new trials.'),
        indent=2,allow_nan=False)+'\n')
    print('Passed 6 archived outcomes, 8 ideal trajectories and 6 fault tests.')

"""Public-sensor reachability and bounded synthetic follower checks only."""
from types import SimpleNamespace
from unittest.mock import patch
from hybrid_floor_compare import *
from hybrid_floor_ik import sim
import hybrid_floor_park as park


def participant():
    def stage(phase):w.phase=phase
    def fail(reason):w.failed=reason
    w=SimpleNamespace(_stage=stage,_fail=fail,_command=lambda *args:None,done=False,failed=None,
                      pressure=None,sides=None,gate=SimpleNamespace(retained=lambda:True))
    helper=park.install(w)
    return w,helper


def samplecase(folder,start):
    path=D/folder
    loaded=readings(path)
    if loaded is None:return
    a,b,data=loaded
    prefix='diagnostic_' if 'diagnostic'in folder else ''
    zz=dict(np.load(path/(prefix+'robot.npz')))
    cmd=np.load(path/('diagnostic_commands.npz'if prefix else 'trace.npz'))['cmd']
    f=dict(np.load(D/'floor.npz'))
    point=data['tip'][a]
    goal=point[:2]+data['frame'][a,:2,:2]@f['right'][:2]
    goal[1]=max(goal[1],point[1]-.09)
    begin=start//4
    if prefix:
        gate=json.loads((path/'diagnostic_control.json').read_text())['gate']
        gate=[dict(s,tick=s['tick']+4*b)for s in gate]
    elif (path/'handoff.json').exists():
        gate=json.loads((path/'handoff.json').read_text())['gate']
    else:
        gate=json.loads((path/'wrist-evidence.json').read_text())
    sensors={s['tick']:s for s in gate}
    w,h=participant()
    w.pressure=SimpleNamespace(armed=True,phase='lower',touch=None,age=0,column=goal,
                               floor=float(f['right'][2]+data['root'][begin,2]),rate=float(f['rate']))
    for i in range(begin,min(len(data['t']),begin+45)):
        w.diag=4*i
        obs={k:zz[j][i]for k,j in zip(['joint_pos','eef_pos','eef_quat','gripper_pos'],['q','p','r','g'])}
        sample=sensors[w.diag]
        assert abs(sample['angle']-obs['gripper_pos'][1])<1.e-5
        if not all(sensors[w.diag-lag]['state']=='held' for lag in range(0,24,4)):continue
        prev=cmd[w.diag-1]
        original=w._command(obs,prev,sample)
        if h.active:
            assert original is not None and np.allclose(original[:7],prev[:7])
            pos=park._measured(obs)
            diff=np.array(h.events[0]['shift'])
            j0=sim(data['q'][i],data['local'][i],[0.,0.])
            j1=sim(data['q'][i],data['local'][i],diff)
            print(folder,'begins',w.diag,'shift',diff.round(3),'IK',j0.round(1),'->',j1.round(1))
            return w,h,obs,sample,prev,pos
    print(folder,'no intervention')


def synthetic(context,scale,check=None):
    import copy
    w,h,obs,sample,prev,pos=context
    w2,h2=participant();w2.pressure=copy.deepcopy(w.pressure)
    w2.diag=w.diag
    tips,local,root,frame=[a.copy()for a in pos]
    held=sample.copy()
    peak=0.
    for i in range(75):
        if check and i>=4:
            if check=='load':held['angle']=1.73
            if check=='stall':held['fresh']=False
            if check=='left':tips[0]=tips[1]+.04
        with patch.object(park,'_measured',lambda obs:(tips.copy(),local.copy(),root.copy(),frame.copy())):
            cmd=w2._command(obs,prev,held)
        assert cmd.shape==(20,) and np.isfinite(cmd).all() and cmd[15]<0
        e=cmd[7:10]-prev[7:10]
        assert abs(e).max()<.00790
        velocity=np.array([cmd[16]+cmd[17],cmd[17]-cmd[16]])*.5
        assert np.linalg.norm(velocity)<.07501
        if not h2.active:
            assert not cmd[16:].any()
            if check:assert w2.failed
            else:
                assert not w2.failed and h2.events[-1]['event']=='settled'
                print('follower',scale,i+1,'samples',round(h2.events[-1]['move'],3),'peak error',round(peak,3))
            return
        dx=frame@np.r_[velocity*(.08*scale),0.]
        root+=dx
        tips[0]+=dx
        tips[1]+=dx+frame@e
        local+=e
        peak=max(peak,np.linalg.norm(tips[1,:2]-w2.pressure.column))
        prev=cmd;w2.diag+=4
    raise AssertionError('no terminal decision')


if __name__=='__main__':
    for folder,t in zip(FOLDERS,[2500,1864,2364,3828,2444,1868]):
        res=samplecase(folder,t)
        if res is not None:
            for ratio in [.65,1.,1.15]:synthetic(res,ratio)
            for reason in ['load','stall','left']:synthetic(res,1.,reason)

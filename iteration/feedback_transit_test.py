"""Public measurement replay of wall handoffs and near-stationary steering."""
import copy
from types import SimpleNamespace
import numpy as np
from hybrid_wipe import _measured
from hybrid_launch import read,H,plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from feedback_contact_control import release_vibration
from feedback_wrist_response import stationary_window,supported_exit
from feedback_exit import Progress
from feedback_after_release_test import eligibility


def plan():
    base={r['scene']:r for r in plan_for('whole-feedback')}
    runs=plan_for('whole-transit')
    assert len(runs)==len(base)==20
    for i in range(10):assert cases(runs,i)==(2*i,2*i+1)
    for a in runs:
        assert a==dict(base[a['scene']],withdraw_progress=True,settle_entry=True,post_release=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,settle_entry=True)
    Profile(**opts)
    for update in (dict(wall='repress'),dict(surface_checks=False),dict(settle_entry=1)):
        try:Profile(**{**opts,**update})
        except ValueError:continue
        raise AssertionError(update)


def replay(path):
    folder=H/path
    data=read(folder/'handoff.json')
    start=next(q['tick'] for q in data['wiped']if q['phase']=='sides_clear_x')+4
    gate={q['tick']-start:q for q in data['gate']}
    last=data['wiped'][-1]['tick']-start
    with np.load(folder/'robot.npz')as z:
        q,p,r,prev=(z[k]for k in ('q','p','r','prev'))
    def pose(t):
        n=(start+t)//4
        tip,local,root,mat=_measured(dict(joint_pos=q[n],eef_pos=p[n],eef_quat=r[n]))
        return tip[1],local,root,mat,prev[n,7:10]
    org=np.asarray(data['seat_reference']['center'])
    return pose,gate,data,last,org


def entry(path):
    pose,gate,h,b,org=replay(path)
    f=h['sides'][-1]
    assert f['wait_load']==10 and h['wiped'][-1]['reason']=='unstable entry load'
    g=SimpleNamespace(samples=[gate[i]for i in range(b-36,b+1,4)],retained=lambda:True)
    p,l,root,B,cmd=pose(b)
    normal=np.array([-1,0])if f['face']=='x_neg' else np.array([0,-1])
    w=SimpleNamespace(gate=g,faces=[f],frame=B,missing=0,halt=None,normal=normal,
        _finger_tick=g.samples[-1]['tick'],origin=org,load=gate[-4]['angle'],
        height=f.get('height',p[2]),floor=p[2]-.105,rate=.00789,
        v=np.zeros(2),entry=np.array(f['target_tip']),body_step=np.linalg.norm(root-pose(b-4)[2]))
    for change in ('missing','pose','drift','grip','step','motion','edge','offset'):
        a=copy.deepcopy(w)
        if change=='missing':a.gate.samples[-3]['fresh']=False
        elif change=='pose':a.gate.samples[-2]['aligned']=False
        elif change=='drift':a.gate.samples[1]['tick']-=4
        elif change=='grip':a.gate.samples[-4]['angle']+=.052
        elif change=='step':a.body_step=.0021
        elif change=='motion':a.v[0]=.1
        elif change=='edge':a.entry[0]+=.04
        elif change=='offset':a.origin[:2]=p[:2].copy()
        assert release_vibration(a,b,p,l,cmd) is None,change
    old=cmd.copy()
    for i in range(18):
        # Simulate tracking exactly. The recorded pose only supplies the trigger.
        z=B@(cmd-old)
        new=release_vibration(w,b+4*i,p+z,l+cmd-old,cmd)
        assert new is not None and abs(z[2])<=.00301
        assert np.max(abs(B@(new-cmd)))<=.000751
        assert np.linalg.norm((B@(new-old))[:2])<1.e-6
        cmd=new
    np.testing.assert_allclose(cmd,old,atol=1.e-7)
    assert f['entry_relief']['peak']>.002 and 'restored'in f['entry_relief']
    assert release_vibration(w,b+100,p,l,cmd)is None
    print(path,'would attempt one bounded unloading adjustment')


def far(path,expected):
    pose,g,h,b,org=replay(path)
    f=next(x for x in h['sides']if x['face']=='x_neg')
    assert f['reason']=='pressure limit'
    r=f['retreat']
    n=np.array([-1.,0.])
    a=[]
    load=g[f['approach']]['angle']
    for t in range(r-72,r+1,4):
        p,l,root,B,cmd=pose(t)
        fresh=g[t]['fresh'] and g[t]['aligned']and g[t]['state']=='held'
        a.append((t,float((p[:2]-org[:2])@n),p[1],p[2],
                  float((B@(cmd-l))[:2]@n),g[t]['angle']-load,int(fresh)))
    assert (stationary_window(a,r)is not None)==expected
    assert stationary_window(a[-7:],r)is None
    if not expected:return
    t=f['clear']
    p,l,root,B,cmd=pose(t)
    gate=SimpleNamespace(samples=[g[i]for i in range(t-20,t+1,4)],retained=lambda:True)
    w=SimpleNamespace(faces=[f],far_load_samples=a,phase='retreat',good=6,missing=0,
                      halt=None,gate=gate,_finger_tick=g[t]['tick'],side_load=load,
                      load=g[-4]['angle'],body_step=np.linalg.norm(root-pose(t-4)[2]),
                      origin=org,normal=n,tangent=np.array([0,1]),
                      center=np.array(f['target_tip']),floor=p[2]-.1,height=f['height'])
    def new_start(t,p):w.phase='align'
    w.start=new_start
    lag=B@(cmd-l)
    for kwargs in (dict(good=5),dict(phase='contact'),dict(halt=t),dict(missing=1),dict(side_load=0.),
                   dict(far_load_samples=[]),dict(body_step=.003),dict(_finger_tick=w._finger_tick-4)):
        test=copy.copy(w)
        vars(test).update(kwargs)
        assert not supported_exit(test,t,p,lag,g[t]) and w.phase=='retreat',kwargs
    assert supported_exit(w,t,p,lag,g[t]),path
    assert f['reason']=='pressure limit' and f['cleared_after_pressure']==t
    print(path,'sustained hold and unloaded grip confirmed')


def withdrawal():
    pose,g,h,b,org=replay('whole-feedback/103919/0')
    obs=Progress([])
    for i in range(b-80,b+1,4):
        p,l,root,B,cmd=pose(i)
        w=SimpleNamespace(phase='clear_x',faces=[],halt=None,body_step=np.linalg.norm(root-pose(i-4)[2]),
            gate=SimpleNamespace(retained=lambda:True),stage=0,load=g[-4]['angle'])
        allowed=obs.clear(w,i,np.linalg.norm(org[:2]+[.155,-.18]-p[:2]),B@(cmd-l),g[i])
    assert allowed and b==264
    print('Verified forward withdrawal at timeout',obs.log[-1])


def already_supported():
    from feedback_wrist_response import WristCheck
    h=read(H/'whole-feedback/103919/4/handoff.json')
    f=h['sides'][-1].copy()
    f.update(f.pop('prior_press'))
    w=WristCheck.__new__(WristCheck)
    w.calibrated_retry=w.link_check=w.load_only=True
    w.rate=float(np.load('out/recheck/floor.npz')['rate'])
    assert w.needs_retest(f)
    w.settle_entry=True
    assert not w.needs_retest(f) and f['support_on_release']
    for key in ('onset','end','flex','lead'):
        alt=dict(f,unloading=dict(f['unloading']))
        alt['unloading'][key]=0.
        assert w.needs_retest(alt)


def heading():
    d=H/'whole-release/103853/4'
    l=read(d/'handoff.json')['later']
    rows=[r for r in l['closure_log']if r['phase']in ('drive','stop')]
    w,z,out,_=eligibility('whole-release',103853,4)
    w.post_release=True
    w.since=rows[0]['tick']
    w.restore_yaw=True
    w.hold=0
    w.vprev=np.zeros(3)
    w.yaw_limit=abs(rows[0]['pose'][2])+.012
    for r in rows[1:]:
        command=out.copy()
        command[14:16]=1.
        p=np.asarray(r['pose'])
        z=dict(z,tip=np.asarray(r['tip']),grip=np.asarray(r['grip']))
        w.restore(command,z,p,np.asarray(r['lag']),r['tick'])
        assert not w.cause and np.max(np.abs(command[16:]))<=.151
        if not w.restore_yaw:break
    assert w.hold==0 and not w.restore_yaw and abs(p[2])<=.033 and not w.vprev.any()
    assert w.heading_restored<rows[-1]['tick']
    print('Heading handoff screen',w.heading_restored,abs(p[2]))


if __name__=='__main__':
    plan()
    entry('whole-feedback/103919/1')
    entry('whole-pivot/103697/4')
    far('whole-feedback/103919/5',True)
    far('whole-next/101674/3',True)
    far('whole-pivot/103697/9',False)
    withdrawal()
    already_supported()
    heading()
    print('Transit and closure checks passed')

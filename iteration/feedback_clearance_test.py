"""Public observations only. Check the unloaded finger-clearance branch and its vetoes."""
from types import SimpleNamespace as S
import numpy as np
from scipy.spatial.transform import Rotation as R
from hybrid_wipe import _measured
from feedback_press_retry import Again, little_link_response, pivot_about_world_y
from feedback_paired import H,read
from hybrid_launch import plan_for
from feedback_pair_worker import cases

def screen(path,enabled=True,stale=None):
    d=H/path
    h=read(d/'handoff.json')
    g={a['tick']:a for a in h['gate']}
    def first(k):
        return next((r['tick'] for r in h['wiped'] if r['phase']==k),None)
    wall,b,ex,seat,lower=map(first,('wall','dwell','exit','seat','center'))
    if None in (wall,b,ex,seat,lower) or ex-b!=48:return
    with np.load(d/'robot.npz')as z:
        points={k:z[k]for k in ('q','p','r','g','prev')}
    with np.load(d/'trace.npz')as z:cmd=z['cmd']
    def obs(t):
        i=t//4
        return dict(joint_pos=points['q'][i],eef_pos=points['p'][i],eef_quat=points['r'][i],gripper_pos=points['g'][i])
    point=lambda t:_measured(obs(t))[0][1]
    p=S(depart=point(wall),side_load=g[wall]['angle'],load=g[lower]['angle'],
        origin=np.asarray(h['seat_reference']['center']),bottom=point(seat)[2],
        halt=None,wall_touch=None,wall=wall,age=0,phase='wall')
    w=S(pressure=p,gate=S(),failed=None,sides=None,done=False,near=S(total=0.))
    f=Again(pitch_retry=True)
    f.protect_retry=True
    f.finger_clearance=enabled
    for t in range(wall,min(ex+112,len(cmd)),4):
        if t not in g:break
        past=[g.get(i,{})for i in range(t-20,t+1,4)]
        w.gate.retained=lambda:all(s.get('fresh') and s['aligned']and s['state']=='held'for s in past)
        w.diag=t
        p.age=t+4
        p.wall_touch=b if t>=b else None
        p.phase='exit' if t>=ex else ('dwell' if t>=b else 'wall')
        w.near.total=next((r['bias']for r in reversed(h.get('near',[])) if r['t']<=t and 'bias' in r),0.)
        sample=g[t]if t-b!=stale else dict(g[t],fresh=False)
        prev=cmd[t-1].copy()
        out=cmd[t].copy()
        result=f.apply(w,obs(t),prev,out,sample)
        if f.free_pitch is not None:
            assert p.phase=='exit' and f.flag and f.light and not f.closed
            assert f.log[-2]['action']=='free_start'
            assert g[t]['state']=='held' and abs(w.near.total)<1e-6
            np.testing.assert_array_equal(result,prev)
            return t
        if f.started is not None or f.closed:return
        np.testing.assert_array_equal(result,cmd[t])


def math_checks():
    rng=np.random.default_rng(142)
    for _ in range(64):
        frame=R.random(random_state=rng).as_matrix()
        origin=R.random(random_state=rng)
        goal=origin
        shift=np.zeros(3)
        for __ in range(4):
            nex,delta=pivot_about_world_y(goal,frame,.005)
            shift+=delta
            assert np.linalg.norm(delta)<=.001051
            goal=nex
        error=frame@goal.as_matrix()@origin.as_matrix().T@frame.T
        np.testing.assert_allclose(R.from_matrix(error).as_rotvec(),[0.,.02,0.],atol=1.e-8)
        np.testing.assert_allclose(shift-.21*goal.as_matrix()[:,0],-.21*origin.as_matrix()[:,0],atol=1.e-9)
    a=np.array([[k,0.,0.,0.,1.]for k in range(-32,57,4)])
    assert little_link_response(a,0)
    for i,k,v in ((9,1,.006),(-3,3,.006),(2,4,0),(1,2,np.nan),(4,0,51)):
        b=a.copy()
        b[i,k]=v
        if i==9:b[9:12,k]=v
        assert not little_link_response(b,0)
    assert not little_link_response(a[:-1],0)


def check_plan():
    base={r['scene']:r for r in plan_for('whole-verified')}
    plan=plan_for('whole-clearance')
    assert plan_for('whole-pivot')==plan
    for k in range(10):assert cases(plan,k)==(2*k,2*k+1)
    assert len(plan)==len(base)==20
    for r in plan:assert dict(base[r['scene']],finger_clearance=True)==r


def recorded():
    paths=['whole-verified/102702/14','whole-verified/102702/17','whole-sensing/102510/9']
    for path in paths:
        when=screen(path)
        print('Observed first eligibility',path,when,flush=True)
        assert when is not None
        assert screen(path,False)is None
        assert screen(path,stale=44)is None
    for path in ('unwind-pairs/102750/4','whole-support/102642/12',
                 'whole-support/102642/16','whole-soft/102778/1'):
        assert screen(path)is None,path
    print('Early and delayed load controls unchanged on the selected observations')


def measured_response(tracking=True,loss=False,slip=False):
    # No sensor or physics outcome is inferred from commanded motion.
    from feedback_press_retry import UnloadedPitch
    owner=Again()
    ctrl=UnloadedPitch(0,np.zeros(3))
    near=S(total=0.)
    p=S(wall=1,wall_touch=4,phase='exit',age=100)
    w=S(pressure=p,near=near,departure=S(since=90,history=[1.,2.]),_stage=lambda s:None)
    prev=np.zeros(20,dtype='f')
    prev[[6,13]]=1.
    prev[14:16]=[1.,-1.]
    prev[7:10]=[.41,.26,1.32]
    frame=R.from_euler('z',.7).as_matrix()
    ref=frame*np.array([1.,-1.,-1.])
    fallback=prev.copy()
    fallback[7]-=.008
    for t in range(0,68,4):
        if loss and t==12:continue
        rot=R.from_quat(prev[10:14])
        local=prev[7:10] if tracking else np.array([.41,.26,1.32])
        now=frame@rot.as_matrix()*[1.,-1.,-1.] if tracking else ref
        tip=np.array([.006 if slip and t==16 else 0.,0.,0.])
        out=ctrl.command(owner,w,prev,fallback,t,frame,local,tip,now,rot,0.,0.)
        if out is not fallback:
            assert np.array_equal(out[:7],prev[:7]) and np.array_equal(out[14:],prev[14:])
            assert np.linalg.norm(out[7:10]-prev[7:10])<.001051
        if owner.closed:break
        prev=out
    assert owner.closed
    if tracking and not(loss or slip):
        assert owner.rearmed and near.keep_unloaded_pose and p.wall is None and p.wall_touch is None
        assert w.departure.since is None and not w.departure.history
        assert ctrl.ready==3 and np.isclose(ctrl.total,.020)
    else:
        assert not owner.rearmed and not getattr(near,'keep_unloaded_pose',False)
        assert out is fallback and p.phase=='exit'


def support_offset(fault=None):
    # Hold the actual request constant until the first commanded increment.
    # All readings after the increment belong to a different policy.
    from feedback_press_retry import UnloadedPitch
    d=H/'whole-clearance/103453/0'
    history=read(d/'handoff.json')['press_retry']
    stamp=next(r['tick'] for r in history if r['action']=='free_start')
    assert history[-1]['action']=='withdrawal still moving'
    assert history[-1]['total']==0.
    with np.load(d/'robot.npz') as saved:
        seq={k:saved[k]for k in ('q','p','r','prev')}
    owner=Again()
    for t in range(stamp,stamp+28,4):
        i=t//4
        obs=dict(joint_pos=seq['q'][i],eef_pos=seq['p'][i],eef_quat=seq['r'][i])
        tip,local,_,frame=_measured(obs)
        if t==stamp:ctrl=UnloadedPitch(stamp,tip[1])
        prev=seq['prev'][i].copy()
        if fault=='lateral':local=local+frame.T@[0.,.008,0.]
        if fault=='rising' and t>=stamp+20:local=local+frame.T@[0.,0.,.0004]
        now=R.from_quat(obs['eef_quat'][1]).as_matrix()
        goal=R.from_quat(prev[10:14])
        desired=frame@goal.as_matrix()*[1.,-1.,-1.]
        lag=np.linalg.norm(prev[7:10]-local)
        angle=R.from_matrix(now.T@desired).magnitude()
        if fault=='tracking':angle=.024
        fallback=prev.copy()
        fallback[7]-=.004
        out=ctrl.command(owner,None,prev,fallback,t,frame,local,tip[1],now,goal,lag,angle)
        if owner.closed:break
        if ctrl.total>0.:break
    if fault:
        assert owner.closed and ctrl.total==0. and out is fallback,fault
    else:
        assert not owner.closed and ctrl.total==.005 and t==stamp+24
        assert np.linalg.norm(out[7:10]-prev[7:10])<.001051
        print('Measured vertical support permitted first 5 mrad request at',t)


if __name__=='__main__':
    for fault in (None,'lateral','rising','tracking'):support_offset(fault)
    measured_response()
    measured_response(tracking=False)
    measured_response(loss=True)
    measured_response(slip=True)
    math_checks()
    check_plan()
    recorded()

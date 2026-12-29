"""Check finger feedback online with development observations up to the first change."""
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from feedback_fingers import FingerCheck,bind,response,unopposed,weak
from feedback_paired import H,read
from feedback_contact_control import Coordinated
from hybrid_wipe import _measured

class Reference:
    def start(self,t,p):
        self.phase='raise'
    def prepare(self,obs,prev):return None
    def advance(self,t,p,local,target,sample):
        if t==self.mark:self.phase='contact'
        if t==self.retreat:self.phase='retreat'
        if t==self.clear:
            self.good=6
            self.start(t,p)
        return self.candidate

class Mock(FingerCheck,Reference):
    halt=None
    missing=0
    phase='approach'
    rate=.010
    normal=np.array([0.,1.])
    tangent=np.array([1.,0.])

def check(case,hazard=None,*,kind=Mock,history=24,record=None):
    folder=H/case
    h=read(folder/'handoff.json')
    f=next((r.copy()for r in h['sides'] if r['face']=='y_pos'),None)
    if f is None or any(f.get(k)is None for k in ('approach','contact','retreat','clear')):return
    start=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4
    by_t={r['tick']:r for r in h['gate']}
    with np.load(folder/'robot.npz')as z:q={k:z[k] for k in ('q','p','r','g')}
    with np.load(folder/'trace.npz')as z:cmd=z['cmd']
    w=kind()
    if record is not None:record.append(w)
    w.faces=[f]
    w.height=f['height']
    w.origin=np.asarray(h['seat_reference']['center'])
    w.center=np.array(f['target_tip'])-.155*w.normal
    w.side_load=by_t[start+f['approach']]['angle']
    w.stage=f['approach']
    w.contact_motion=[];w.contact_history=[]
    w.mark=f['contact'];w.retreat=f['retreat'];w.clear=f['clear']
    z=next(v['tick'] for v in h['wiped'] if v['phase']=='seat')
    def measure(t):
        i=t//4
        obs=dict(joint_pos=q['q'][i],eef_pos=q['p'][i],eef_quat=q['r'][i],gripper_pos=q['g'][i])
        tip,local,_,w.frame=_measured(obs)
        w.prepare(obs,cmd[t-1])
        return tip[1],local
    w.floor=measure(z)[0][2]
    w.start(0,None)
    w.phase='approach'
    if hazard=='repeat':f['prior_press']={'reason':'dwell'}
    if hazard=='pressure':f['reason']='pressure limit'
    if hazard=='partial':f['retreat_distance']=.050
    for t in range(w.mark-history,w.clear+1,4):
        tick=t+start
        p,local=measure(tick)
        prior=cmd[tick-1,7:10]
        w.candidate=cmd[tick,7:10]
        recent=[by_t[j].copy()for j in range(tick-20,tick+1,4)]
        if hazard=='stale':recent[-1]['fresh']=False
        if hazard=='lost':recent[-1]['state']='lost'
        w.gate=SimpleNamespace(samples=recent,retained=lambda:all(r['fresh']and r['state']=='held' and r['aligned']for r in recent))
        result=w.advance(t,p,local,prior,recent[-1])
        if f.get('free_ticks'):
            assert t-w.mark==16 and w.stage==f['approach'] and w.phase=='approach'
            assert np.max(np.abs(result-prior))<=w.rate+.000001
            assert abs((w.frame@(result-local))[1])<.00751
            return 'moving'
        if t==w.clear and w.phase=='approach':
            assert f['prior_press']['clear']==w.clear and not f['contact']and f['approach']==t
            assert 0.<f['prior_press']['height']-f['height']<.0081
            assert f['prior_press']['reason']=='dwell'and f['prior_press']['retreat_distance']>.070
            # Second clearance must terminate normally.
            w.phase='retreat';w.start(t,p)
            assert w.phase=='raise'
            return 'again'
        assert np.array_equal(result,w.candidate)

def test():
    w=SimpleNamespace(sides=None,side_factory=Coordinated)
    bind(w)
    bound=w.side_factory
    bind(w)
    assert issubclass(bound,Coordinated) and bound is w.side_factory
    assert response([])is None
    x=np.zeros((11,9));x[:,0]=np.arange(11)*4
    x[:,1]=np.linspace(.260,.262,11)
    x[:,7:]=[.005,1.]
    assert unopposed(x)
    for key,v in [(0,0.),(1,.218),(3,np.nan),(5,.0011),(7,.008),(8,0.)]:
        y=x.copy();y[-1,key]=v
        assert not unopposed(y)
    z=np.zeros((12,9));z[:,0]=np.arange(12)*4
    z[:,1]=.27;z[:,7:]=[.005,1.]
    z[-2,2]=.002
    assert weak(z)
    z[-1,3]=.002
    assert not weak(z)
    for i,expected in [(0,None),(4,'again'),(10,'moving'),(13,'again'),(14,'again'),(15,None)]:
        case=f'whole-next/101674/{i}'
        value=check(case)
        print(i,value)
        assert value==expected
        if not expected:continue
        for h in ('stale','lost','repeat')+ (('partial','pressure')if value=='again'else ()):
            assert check(case,h)is None
    from feedback_pair_worker import cases
    from hybrid_launch import plan_for
    plan=plan_for('finger-sense')
    assert len(plan)==16
    for j in range(8):
        u,v=cases(plan,j)
        assert plan[u]['scene']==plan[v]['scene']
        bad=plan.copy();bad[v]=dict(plan[v],check_fingers=not plan[v]['check_fingers'])
        try:cases(bad,j)
        except AssertionError:pass
        else:raise AssertionError('wrong intervention assigned')
    print('Finger feedback and launch isolation passed.')

if __name__=='__main__':test()

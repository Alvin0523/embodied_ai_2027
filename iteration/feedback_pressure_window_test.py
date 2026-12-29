"""Test the side-specific pressure windows with the actual prior commands."""
from types import SimpleNamespace as Obj
import numpy as np
from hybrid_wipe import _measured
from feedback_paired import H,read
from feedback_pressure_window import PressureWindow,plateau,ease_window

class Baseline:
    def advance(self,t,p,local,target,sample):
        if t-self.faces[-1]['contact']>=self.hold_ticks:self.phase='retreat'
        return self.candidate

class TestGuard(PressureWindow,Baseline):
    confirm_plateau=True
    halt=None
    missing=0
    phase='contact'
    rate=.010


def measure(name,face):
    path=H/name
    h=read(path/'handoff.json')
    f=next((a.copy()for a in h['sides']if a['face']==face),None)
    if f is None or any(f.get(k)is None for k in ('approach','contact','retreat')):return
    start=next((r['tick']for r in h['wiped'] if r['phase']=='sides_clear_x'),None)
    if start is None:return
    start+=4
    f.pop('load_transition',None)
    f.pop('early_relief',None)
    w=TestGuard()
    w.faces=[f]
    w.far_samples=[]
    w.hold_ticks=32 if face=='x_neg'else 76
    by_t={r['tick']:r for r in h['gate']}
    w.normal=np.array([-1.,0.])if face=='x_neg'else np.array([0.,1.])
    w.origin=np.array(h['seat_reference']['center'])
    w.center=np.array(f['target_tip'])
    w.tangent=w.normal[::-1]*[1,-1]
    w.side_load=by_t[start+f['approach']]['angle']
    with np.load(path/'trace.npz')as data:c=data['cmd']
    with np.load(path/'robot.npz')as data:q={k:data[k]for k in ('q','p','r','g')}
    for t in range(f['contact']-28,f['retreat'],4):
        j=start+t
        if j>=len(c)or j not in by_t:break
        i=j//4
        obs=dict(joint_pos=q['q'][i],eef_pos=q['p'][i],eef_quat=q['r'][i],gripper_pos=q['g'][i])
        tips,local,root,w.frame=_measured(obs)
        p=tips[1]
        target=c[j-1,7:10]
        w.candidate=c[j,7:10]
        samples=[by_t[k]for k in range(j-20,j+1,4) if k in by_t]
        w.gate=Obj(samples=samples,retained=lambda:len(samples)==6 and all(
            a['fresh'] and a['aligned'] and a['state']=='held'for a in samples))
        sample=samples[-1]
        if t>=f['contact']:
            out=w.advance(t,p,local,target,sample)
            if f.get('early_relief')is not None:
                assert w.phase=='retreat'and t-f['contact']==w.hold_ticks
                return j,'retreat'
            if f.get('load_transition')is not None:
                delta=w.frame@(out-w.candidate)
                assert -.00076<delta[1]<-.00054 and abs(delta[2])+abs(delta[0])<1e-7
                assert abs((w.frame@(out-local))[1]-.00385)<1.e-6
                return j,'ease'
            np.testing.assert_array_equal(w.candidate,out)
        if w.gate.retained():
            w.far_samples.append((t,float((p[:2]-w.origin[:2])@w.normal),
                float((p[:2]-w.center)@w.tangent),float(p[2]),
                float((w.frame@(target-local))[:2]@w.normal),abs(sample['angle']-w.side_load)))


def check():
    for key,face,expected in [('whole-next/101674/3','x_neg','retreat'),
                              ('whole-next/101674/6','x_neg','retreat'),
                              ('travel-press/101894/1','x_neg',None),
                              ('travel-press/101894/0','y_pos','ease'),
                              ('wall-combine/101466/2','y_pos','ease'),
                              ('whole-next/101674/0','x_neg',None),
                              ('whole-next/101674/1','y_pos',None),
                              ('whole-next/101674/5','y_pos',None)]:
        res=measure(key,face)
        print(key,face,res)
        assert expected==(res and res[1])
    a=np.array([[4*i,.245,-.002,1.04,.004,.0043]for i in range(8)])
    assert not plateau(a,20)
    a[-2,5]=.0027
    assert plateau(a,20)
    assert not plateau(a,4)
    for k,v in [(0,33),(1,.23),(2,.012),(3,1.07),(4,.009),(5,.0051),(5,float('nan'))]:
        z=a.copy();z[-1,k]=v
        assert not plateau(z,20)
    assert ease_window([-.003,-.0021,-.0017],8,.251,.003,-.006,.004,.0045)
    assert not ease_window([-.003,-.0021,-.0017],8,.251,.003,-.006,.006,.0045)
    assert not ease_window([-.003,.0021,-.0017],8,.251,.003,-.006,.004,.0045)
    print('Pressure and transition checks passed.')
if __name__=='__main__':check()

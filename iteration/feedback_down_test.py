"""Counterfactual command audit. Does not predict post-change physics."""
from types import SimpleNamespace as Obj
import numpy as np
from feedback_downstroke import Downstroke,early_step,prior,bind
from feedback_paired import H,read
from hybrid_wipe import _measured

class Base:
    def advance(self,t,p,local,target,sample):
        if self.faces[-1]['contact']==t:self.phase='contact'
        return self.candidate
class Mock(Downstroke,Base):
    halt=None
    missing=0
    phase='approach'
    rate=.010

def check(case):
    path=H/case
    h=read(path/'handoff.json')
    f=next((a.copy()for a in h.get('sides',[])if a['face']=='y_pos'),None)
    if f is None or any(f.get(k)is None for k in ('approach','contact')):return
    start=next(r['tick']for r in h['wiped'] if r['phase']=='sides_clear_x')+4
    w=Mock()
    w.faces=[f];w.normal=np.array([0.,1.]);w.stroke_prior=prior()
    w.origin=np.array(h['seat_reference']['center'])
    w.height=f.get('height')
    if w.height is None:return
    by_t={r['tick']:r for r in h['gate']}
    w.side_load=by_t[start+f['approach']]['angle']
    with np.load(path/'trace.npz')as data:c=data['cmd']
    with np.load(path/'robot.npz')as data:q={k:data[k]for k in ('q','p','r','g')}
    last=None
    for k in range(0,29,4):
        t=f['contact']+k
        j=start+t
        if j>=len(c)or j not in by_t or (f.get('retreat')is not None and t>=f['retreat']):break
        i=j//4
        obs=dict(joint_pos=q['q'][i],eef_pos=q['p'][i],eef_quat=q['r'][i],gripper_pos=q['g'][i])
        tips,local,root,w.frame=_measured(obs)
        p=tips[1]
        w.obs_joint=float(q['q'][i,54])
        w.last=last if last is not None else p
        last=p
        target=c[j-1,7:10]
        w.candidate=c[j,7:10]
        samples=[by_t[tick]for tick in range(j-20,j+1,4)if tick in by_t]
        w.gate=Obj(samples=samples,retained=lambda:len(samples)==6 and all(
            a['fresh'] and a['aligned'] and a['state']=='held'for a in samples))
        result=w.advance(t,p,local,target,samples[-1])
        if not np.array_equal(result,w.candidate):
            assert 4<=k<=24 and w.gate.retained()
            assert np.max(np.abs((w.frame@(result-w.candidate))[:2]))<1.e-6
            dz=float((w.frame@(result-target))[2])
            assert -.000951<=dz<=1e-7
            assert np.max(abs(result-target))<=w.rate+1.e-8
            assert 0<w.stroke_used<=w.stroke_prior+1.e-8
    return f.get('vertical')

def test():
    a=[4,.0036,0.,0.,-.115,.26,.006,.001,.004,.012,.03,.00015]
    assert abs(early_step(*a)-.0009)<1e-7
    for i,bad in [(0,28),(0,0),(3,.006),(4,.1),(5,.30),(6,-.016),(7,.004),
                  (8,.007),(9,.001),(10,.001),(11,-.003)]:
        b=a.copy();b[i]=bad
        assert early_step(*b)is None
    for i in range(1,len(a)):
        b=a.copy();b[i]=float('nan')
        assert early_step(*b)is None
    from feedback_contact_control import Coordinated
    w=Obj(sides=None,side_factory=Coordinated)
    bind(w);factory=w.side_factory;bind(w)
    assert w.side_factory is factory and issubclass(factory,Coordinated)
    print('guard cases passed',prior())
    for i in range(14):
        path='whole-next/101674/'+str(i)
        if not (H/path/'summary.json').exists():continue
        r=check(path)
        if r:print(i,len(r['rows']),round(1.e3*sum(x['trim']for x in r['rows']),4))
if __name__=='__main__':test()

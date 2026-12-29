"""Replay the single floor hold decision and the original pressure motion on CPU."""
from pathlib import Path
import json
import numpy as np
from types import SimpleNamespace as S
from hybrid_wipe import _Pressure, _measured
from feedback_floor_support import Floor,loaded_since_seating
from feedback_floor_test import test
H=Path('out/recheck/hybrid')

def check(name):
    d=H/name
    h=json.loads((d/'handoff.json').read_text())
    t=next(x['tick']for x in h['wiped']if x['phase']=='seat')
    g={s['tick']-t:s for s in h['gate']}
    with np.load(d/'robot.npz')as z:q={k:z[k]for k in ('q','r','p','g')}
    def read(off):
        j=(t+off)//4
        o=dict(joint_pos=q['q'][j],eef_pos=q['p'][j],eef_quat=q['r'][j],gripper_pos=q['g'][j])
        return o,_measured(o)[0][1,2]
    obs=next(r for r in h['floor_response']if r['tick']==t+20)
    floor=read(20)[1]-obs['height']
    base=g[20]['angle']-obs['load']
    fired=False
    for on in (False,True):
        p=S(touch=0,phase='seat',halt=None,load=base,floor=floor,bottom=read(0)[1])
        gate=S(retained=lambda:True)
        w=S(done=False,sides=None,failed=None,gate=gate,pressure=p)
        handler=Floor()
        handler.delayed=on
        for i in (20,40):
            w.diag=t+i;p.age=i
            gate.samples=[g[j]for j in range(-28,i+1,4)]
            handler.prepare(w,read(i)[0],g[i])
            if i==20:assert obs['action']==handler.log[0]['action']
        if on:fired=getattr(p,'hold_limit',40)==56
        else:assert not hasattr(p,'hold_limit')
    return fired

def trajectory(ext):
    # Hold an already loaded command. The step that starts lift may not descend.
    p=_Pressure.__new__(_Pressure)
    point=np.array([.2,.15,.96])
    target=point-[0.,0.,.011]
    p.__dict__.update(floor=.93,rate=.008,bottom=.96,halt=None,phase='seat',last=point,
        seat=target.copy(),touch=0,age=40,press=10,press_min=15 if ext else 11,
        column=point[:2],load=1.15,missing=0,lost=None,gate=S(retained=lambda:True))
    if ext:p.hold_limit=56
    sample=dict(angle=1.14,aligned=True,fresh=True,state='held')
    for t in range(40,60,4):
        x=p.step(point,point,np.eye(3),target,sample)
        if t<(56 if ext else 40):
            np.testing.assert_array_equal(target,x)
            assert p.phase=='seat'
        else:
            assert p.phase=='lift' and x[2]>=target[2]
            return
    raise AssertionError('missing lift')

def run():
    test()
    trajectory(True);trajectory(False)
    q=[dict(tick=4*i,angle=1.15,fresh=True,aligned=True,state='held')for i in range(18)]
    for i in (14,15,16):q[i]['angle']-=.004
    assert loaded_since_seating(q,.005)
    assert not loaded_since_seating(q,.003)
    for i,attr,value in [(15,'angle',1.15),(16,'fresh',False),(17,'state','lost'),
                          (7,'angle',1.1534),(13,'tick',40),(17,'angle',float('nan'))]:
        bad=[s.copy()for s in q];bad[i][attr]=value
        assert not loaded_since_seating(bad,.005)
    for case,expected in [('whole-next/101674/19',True),
                          ('whole-next/101674/0',False),('whole-next/101674/15',False)]:
        assert check(case)==expected
    print('Original floor actions, pose hold, late load, freshness and lift checks passed.')

if __name__=='__main__':run()

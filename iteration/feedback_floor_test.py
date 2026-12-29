"""Structural and causal checks for the optional delayed floor response."""
import numpy as np
import feedback_floor_support as floor
from types import SimpleNamespace as S

def test():
    samples=[dict(tick=t,angle=1.4,state='held',fresh=True,aligned=True,
                  detection=[42,54,235 if t<8 else 202]) for t in range(0,52,4)]
    assert floor.area_drop(samples)==33
    assert floor.area_drop(samples[1:]) is None
    assert floor.decide(.028,33,.002,True)=='observe'
    assert floor.decide(.028,115,.002,True)=='normal'
    assert floor.decide(.051,33,.002,True)=='clear'
    assert floor.decide(.051,33,.032,True)=='normal'
    assert floor.decide(.042,144,.0002,True)=='normal'
    assert floor.decide(.042,None,.0002,True)=='normal'
    assert floor.decide(.028,None,.002,True)=='normal'
    assert floor.decide(.028,33,.002,False)=='normal'
    assert floor.decide(float('nan'),33,.002,True)=='normal'
    saved=floor._measured
    try:
        floor._measured=lambda obs:(np.array(([-.40,.20,.42],[.20,0.,obs])),0,0,0)
        gate=S(samples=samples,retained=lambda:True)
        agent=S(pressure=S(floor=0.,origin=np.zeros(3),column=np.array([.20,0.]),halt=None,age=80,
                      touch=60,phase='seat',load=1.4,clear=None,bottom=.052),failed=None,
                done=False,sides=None,diag=850,gate=gate,_stage=lambda phase:None)
        p=agent.pressure
        m=floor.Floor()
        m.prepare(agent,.025,samples[-1])
        assert p.press_min==11 and not m.requested
        m.prepare(agent,.052,samples[-1])
        assert m.requested and not m.retry
        p.phase='settle'
        p.age=180
        p.clear=172
        m.prepare(agent,.116,samples[-1])
        assert not m.retry
        m.prepare(agent,.155,samples[-1])
        assert p.phase=='center' and m.retry and p.touch is None and p.press_min==6
        assert np.allclose(p.column,[.165,0.])
        p.phase='seat'
        p.touch=160
        m.prepare(agent,.053,samples[-1])
        assert not m.requested
    finally:floor._measured=saved
    print('Floor response checks passed')

if __name__=='__main__':test()

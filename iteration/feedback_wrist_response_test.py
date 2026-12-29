"""CPU replay of public measurements to first changed command on the development panel."""
import numpy as np
from types import SimpleNamespace
from feedback_fingers_test import check,Reference,H,read,Coordinated
from feedback_wrist_response import WristCheck,response,bind

class Mock(WristCheck,Reference):
    halt=None
    missing=0
    phase='approach'
    rate=.010
    normal=np.array([0.,1.])
    tangent=np.array([1.,0.])

def run(case,hazard=None,record=None):
    return check(case,hazard,kind=Mock,history=48,record=record)

def test():
    # Synthetic loaded and unloaded intervals with a known free-angle drift.
    t=np.arange(-48,101,4)
    a=np.column_stack([t,.00002*t,np.full_like(t,.271,dtype=float),np.ones(len(t))])
    assert response(a,0,56)['weak']
    a[(t>=0)&(t<=48),1]+=.006
    assert not response(a,0,56)['weak']
    for column,v in [(0,17),(1,np.nan),(2,.12),(3,0)]:
        b=a.copy();b[12,column]=v
        assert response(b,0,56)is None
    assert response(a[:-1],0,56)is None
    assert response(a[1:],0,56)is None
    w=SimpleNamespace(sides=None,side_factory=Coordinated)
    bind(w)
    base=w.side_factory
    bind(w)
    assert issubclass(base,Coordinated) and base is w.side_factory
    stats=[]
    for i in range(20):
        case=f'whole-next/101674/{i}'
        s=read(H/case/'summary.json')
        recorded=[]
        value=run(case,record=recorded)
        if not recorded:continue
        face=recorded[0].faces[-1]
        m=face.get('deflection')
        if not m:
            print(i,s['scene'],'ineligible',face.get('reason'))
            continue
        hit=s['points']['4b_wipe_wall_y_pos']
        print(i,s['scene'],int(hit),value,*(round(1000*m[k],2) for k in ('span','bend','reach')))
        assert value is None or value=='again'
        stats.append([hit,value=='again'])
        if value:
            for bad in ('repeat','pressure','stale','lost','partial'):
                assert run(case,bad)is None
    print('Credited changed',sum(a and b for a,b in stats),'/',sum(a for a,b in stats),
          'Missed changed',sum(not a and b for a,b in stats),'/',sum(not a for a,b in stats))
    assert not any(a and b for a,b in stats)
    assert sum(not a and b for a,b in stats)>=2

if __name__=='__main__':test()

"""Offline release relief tests. No evaluator fields go to the controller."""
from pathlib import Path
import json
import numpy as np

def boundary():
    from hybrid_install import ReleaseCheck
    p=ReleaseCheck()
    step=.01547
    assert p.relieve(4,True,.077,step) is None and not p.pause(48,.005)
    p.mode='both'
    assert p.relieve(4,False,.077,step) is None and p.started is None
    assert p.relieve(8,True,.033,step) is None and p.started is None
    a=p.relieve(12,True,.059,step)
    assert a==.5*step
    assert p.relieve(16,False,.039,step)==0.
    assert -.20*step<=p.relieve(20,False,.022,step)<0
    assert p.relieve(24,True,.034,step) is None
    d=np.array([.026,0.,0.])
    assert not p.recover_xy(d,.055,step).any()
    assert not p.recover_xy(d*.94,.035,step).any()
    moves=[p.recover_xy(d,.036,step) for _ in range(14)]
    assert abs(np.sum(moves,0)[0]-.012)<1.e-8
    assert max(np.linalg.norm(x)for x in moves)<=.002
    try:p.relieve(128,False,.052,step)
    except ValueError:pass
    else:raise AssertionError('no release timeout')
    assert not p.pause(36,.006)
    assert not p.pause(40,.0003)
    assert p.pause(44,.0026) and p.pause(56,.0004)
    assert not p.pause(64,.0003)
    assert not p.pause(120,.01)
    print('Pressure bounds, post-opening delay and timeout passed.')

def trace():
    from hybrid_install import ReleaseCheck
    for run in ('whole-client/101426/4','wall-reserve/101445/1','whole-client/101426/2',
        'whole-client/101426/7','reserve-margin/101502/0','whole-client/101426/13'):
        path=Path('out/recheck/hybrid')/run/'handoff.json'
        if not path.exists():continue
        later=json.loads(path.read_text()).get('later')or {}
        rel=later.get('release')
        if rel is None:continue
        p=ReleaseCheck()
        p.mode='both'
        flags=[]
        for row in later['install_log']:
            lag=row['lag']
            t=row['tick']
            if t in (rel-4,rel):
                if p.relieve(t,True,lag,.01547) is not None:flags.append('pressure')
            if t>rel and p.pause(t-rel,row['grip']):flags.append('reload')
        print(run, 'flags',sorted(set(flags)), 'visually seated',later['seated'])
if __name__=='__main__':
    boundary()
    trace()

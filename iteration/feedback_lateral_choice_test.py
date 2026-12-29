"""Exercise live branch selection without privileged feedback."""
import numpy as np
from types import SimpleNamespace as S
from hybrid_launch import plan_for
from feedback_wipe import install
from feedback_lateral_choice import bind,select


def branch(draw,weights=None,**kw):
    w=install(S(_command=lambda *a:None,sides=None),'pressure_window')
    bind(w,draw=draw,weights=weights)
    base=w.side_factory
    # Use a real class instance for super().moving. Feed it only the public
    # fields used by the free travel check, without running a simulator.
    s=base.__new__(base)
    s.origin=np.zeros(3)
    s.center=np.array([-.152,0.])
    s.frame=np.eye(3)
    s.normal=np.array([0.,1.]);s.tangent=np.array([1.,0.])
    s.phase='approach';s.faces=[dict(face='y_pos')]
    s.side_load=1.14;s.height=1.046;s.obs_joint=-2.69
    s.missing=False;s.halt=None;s.gate=S(retained=lambda:True)
    s.lateral_bias=0.
    v=dict(fresh=True,aligned=True,state='held',angle=s.side_load+.001,tick=5056)
    v.update(kw)
    p=np.array([s.center[0],.188,1.04]);s.last=p-s.frame[1]*.0013
    assert s.moving(p,v,.009)==False
    assert not s.faces[0].get('lateral_choice')
    a=s.moving(p,v,.007)
    x=s.faces[0]['lateral_choice']
    assert a==bool(x['action']) and x['tick']==5056 and x['probability']==(.5 if draw is not None else 1.)
    p[2]=1.1; s.obs_joint=.294
    assert s.moving(p,dict(v,tick=v['tick']+4),.007)==a and x['tick']==5056
    assert not s.moving(p,dict(v,angle=s.side_load+.02),.007)
    return a


def check():
    assert branch(1) and not branch(0)
    assert not branch(None,weights=np.zeros(5))
    assert branch(None,weights=np.array([.01,0.,0.,0.,0.]))
    allrows=plan_for('rl-wall-a')+plan_for('rl-wall-b')
    assert len(allrows)==48 and len({r['scene'] for r in allrows})==24
    for j in range(24):
        p,q=allrows[2*j:2*j+2]
        assert p['scene']==q['scene'] and p['learn_pair']==q['learn_pair']==j
        assert p['learn_draw']+q['learn_draw']==1 and p==dict(q,learn_draw=p['learn_draw'])
        assert p['wallctl']=='pressure_window' and p['steps']==6500
    print('All contact assignments matched. No movement under load and no change at zero weights.')


if __name__=='__main__':check()

"""Replay the early opening estimate on public development observations."""
from copy import deepcopy
import numpy as np
import feedback_unload_fit as archive
from hybrid_install import ReleaseLoad
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile

def plan():
    old={r['scene']:r for r in plan_for('whole-origin')}
    rows=plan_for('whole-compliance')
    assert len(rows)==len({r['scene'] for r in rows})==len(old)==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for r in rows:assert r==dict(old[r['scene']],opening_damping=True)
    opts=dict(surface_checks=True,wrist_response=True,wall='repress',calibrated_retry=True,
              insertion='reactive',release_guard='clear',final_support=True,opening_damping=True)
    Profile(**opts)
    for ch in [dict(soft_mount=True),dict(post_release=True),dict(expert_descent=True),
               dict(landing=True),dict(placement_envelope=True),dict(opening_damping=1),
               dict(release_guard=None,final_support=False,calibrated_retry=False)]:
        try:Profile(**{**opts,**ch})
        except ValueError:continue
        raise AssertionError(ch)

def replay():
    for a,b in zip(archive.out,[ReleaseLoad.mean,ReleaseLoad.sd,ReleaseLoad.coef]):
        np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-6)
    risk=archive.v(archive.x)
    expected=archive.elig&(risk>=.65)
    held,auc=archive.test(archive.x,archive.caught)
    assert archive.perf((held>=.65)&archive.elig)==(16,12,7,1,0)
    assert .919<auc<.922
    fired=0
    for i,a in enumerate(archive.A):
        history=[]
        for j in range(8,12):
            lag,xy,error,g,*tip=a['moves'][j]
            vec=archive.data[i,j]
            history.append(dict(tick=a['at']+(j-8)*4,phase='lower' if j==8 else 'open',
                tip=tip,lag=lag,xy=xy,error=error,grip=g,
                open_lead=[vec[:2].tolist(),vec[3:5].tolist()],open_angle=np.linalg.norm(vec[6:9])))
        w,t=np.array(history[-1]['open_lead'])
        p=ReleaseLoad.probability(history)
        assert abs(p-risk[i])<1.e-7,(p,risk[i])
        move=ReleaseLoad.reduce(history,12,w,t,.0075)
        assert (move is not None)==expected[i],(i,p,move)
        if move is None:continue
        fired+=1
        n=np.linalg.norm
        assert n(move)<=.002501 and n(w+move)<n(w) and n(t+move)<n(t)
        for dt in (4,8,13,16,20,24,120):assert ReleaseLoad.reduce(history,dt,w,t,.0075) is None
        for wa,ta in [(w,-t),(-w,t),(w*0,t),(w,t*0)]:
            assert ReleaseLoad.reduce(history,12,wa,ta,.0075) is None
        for change in (dict(grip=0.),dict(error=.1),dict(phase='withdraw'),
                       dict(tick=0),dict(lag=-.002),dict(open_angle=float("nan"))):
            bad=deepcopy(history)
            bad[-1].update(change)
            assert ReleaseLoad.reduce(bad,12,w,t,.0075) is None
        assert ReleaseLoad.reduce(history,12,w,t,0.) is None
        for dt in (16,20):
            history[-1]['open_damping']=move.tolist()
            history.append(dict(history[-1],tick=a['at']+dt,grip=history[-1]['grip']/2))
            assert ReleaseLoad.reduce(history,dt,-w,-t,.0025) is None
            move=ReleaseLoad.reduce(history,dt,w,t,.0025)
            assert move is not None and n(move)<=.002501
            assert ReleaseLoad.reduce(history,dt,w,t,0.) is None
    assert fired==14 and archive.perf(expected)==(14,12,7,0,0)
    print('255 releases replayed, 14 activations. Start-held-out AUC',auc,
          'predicted, reloaded, timed out, seated, full',archive.perf(archive.elig&(held>=.65)))

if __name__=='__main__':
    plan()
    replay()

"""Validate isolated relief against archived public command history."""
from pathlib import Path
import hashlib,json,sys
from collections import Counter
import numpy as np
from hybrid_install import PlacementEnvelope,supported,TRACKING_ENVELOPE
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def plan():
    base={r['scene']:r for r in plan_for('whole-supported')}
    rows=plan_for('whole-envelope')
    assert len(rows)==len(base)==len({r['scene'] for r in rows})==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for r in rows:assert r==dict(base[r['scene']],placement_envelope=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,release_guard='unwind',
              insertion='reactive',placement_envelope=True)
    Profile(**opts)
    for change in ({'insertion':'mount'},{'release_guard':'clear'},{'expert_descent':True},
                   {'landing':True},{'soft_mount':True},{'placement_envelope':1}):
        try:Profile(**{**opts,**change})
        except ValueError:continue
        raise AssertionError(change)


def replay(path,p):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='a2c0ab5d6158044673b5e0f6a89f234947fdad61af07110c359fd3d9a1e2b5f6'
    seen=Counter()
    controls=0
    for q in json.loads(raw).values():
        if not q['eligible']:continue
        probe=PlacementEnvelope()
        r=q['rows']
        for j,t in enumerate(r):
            if j<1:continue
            tip=np.asarray(t['tip'])
            goal=np.asarray(t['goal'])
            lag=t['lag']
            # Never attribute a new command to observations after an earlier
            # positive support reading, which could already lead to release.
            if supported(p,tip,np.asarray(r[j-1]['tip']),goal,q['peak'],lag,t['grip']):break
            wrist=np.asarray(t['wrist'])
            lead=np.asarray(t['lead'])[:2]
            move=probe.step(r[:j+1],-goal[2],q['peak']-tip[2],goal[:2],
                            np.asarray(t['actual_goal'])[:2],lead,wrist,p)
            if move is None:continue
            assert np.linalg.norm(lead+move[:2])<np.linalg.norm(lead)
            assert np.linalg.norm(wrist+move)<np.linalg.norm(wrist)
            assert 0.<move[2]<.004 and 0.<np.linalg.norm(move[:2])<.0025
            assert lag-move[2]>=TRACKING_ENVELOPE[2]-1.e-8
            seen[(q['seated'],bool(q['release']))]+=1
            break
        if probe.started is None:controls+=1
    assert seen=={(False,False):16,(False,True):4,(True,True):3} and controls==193,seen
    print('First decisions only, prior (seated, released)',dict(seen),'untouched',controls)


def bounds(p):
    def sample(i,**kwargs):
        return dict(dict(tick=i*4,phase='lower',tip=[0.,0.,.4],grip=1.55,lag=.067,
                         error=.076,xy=.032),**kwargs)
    def observe(probe,i,**kwargs):
        a=[sample(i-1),sample(i,**kwargs)]
        return probe.step(a,.03,.27,np.array([.032,0]),np.array([.031,0.]),
                          np.array([.081,0.]),np.array([.048,0.,-.063]),p)
    for trigger in ({'tick':41},{'phase':'carry'},{'grip':1.2},{'lag':.033},
                    {'xy':.02},{'tip':[0.,.001,float('nan')]},{'error':.101}):
        c=PlacementEnvelope()
        assert observe(c,1) is None and observe(c,2,**trigger) is None
        assert observe(c,3) is None
    c=PlacementEnvelope()
    assert observe(c,1) is None
    assert observe(c,2) is not None
    assert observe(c,4) is None and observe(c,5) is None
    c=PlacementEnvelope()
    moves=[x for i in range(25) if (x:=observe(c,i)) is not None]
    assert 1<=len(moves)<=12
    assert np.linalg.norm(np.sum(moves,0)[:2])<=.016001
    assert np.sum(moves,0)[2]<=.026001
    assert all(np.linalg.norm(x)<.005 and x[0]<=0 and x[2]>=0 for x in moves)


if __name__=='__main__':
    p=json.loads(Path('out/recheck/intent-install/profile.json').read_text())
    plan()
    bounds(p)
    replay(Path(sys.argv[1]),p)
    print('History, tracking, displacement, stall, grip and isolation checks passed')

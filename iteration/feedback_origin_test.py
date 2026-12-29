"""Replay calibrated requests and settled alignment windows without issuing actions."""
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
import hashlib,json,sys
from feedback_wrist_response import (approach_reference,steady_reference,
    clearance_reference,bind,possible_miss)
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def plan():
    old={r['scene']:r for r in plan_for('whole-restraint')}
    rows=plan_for('whole-origin')
    assert len(rows)==len({r['scene'] for r in rows})==len(old)==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for r in rows:assert r==dict(old[r['scene']],calibrated_retry=True)
    opts=dict(surface_checks=True,wrist_response=True,wall='repress',calibrated_retry=True,
              insertion='reactive',release_guard='clear',final_support=True)
    Profile(**opts)
    for ch in [dict(surface_checks=False),dict(final_support=False),dict(wrist_response=False),
               dict(glide=True),dict(free_roll=True),dict(retry_after_pressure=True)]:
        try:Profile(**{**opts,**ch})
        except ValueError:continue
        raise AssertionError(ch)


def replay(s):
    assert possible_miss(s['info'])==s['flag']
    if not s['flag']:return
    onset=s['history'][0]['t']-4
    prior=approach_reference(s['row'],s['first'])
    assert s['ref']==prior
    f=dict(weak_contact=True,retry_align=onset,prior_press=dict(reason="dwell"),initial_offset=prior)
    streak=0
    for j,x in enumerate(s['history']):
        f['settling']=s['history'][:j+1]
        elapsed=x['t']-onset
        xy,width=s['xy'][j],s['width'][j]
        new=clearance_reference(f,elapsed,0.,xy,width)
        if new is not None:
            assert prior is None
            for ch in [dict(link_support=1),dict(weak_contact=False),dict(initial_offset=.0035),
                       dict(prior_press=dict(reason='pressure limit'))]:
                assert clearance_reference({**f,**ch},elapsed,0.,xy,width) is None
            for b,l,w in ((.001,xy,width),(0.,.006,width),(0.,xy,.07),(0.,float('nan'),width)):
                assert clearance_reference(f,elapsed,b,l,w) is None
            for key,val in [('motion',.001),('dz',.010),('normal',.008),('t',12),('motion',float('nan'))]:
                changed=[dict(k) for k in f['settling']]
                changed[-1][key]=val
                assert clearance_reference(dict(f,settling=changed),elapsed,0.,xy,width) is None
            f.update(initial_offset=new,clearance_reference_at=x['t'])
        if steady_reference(f,0.,xy,width):
            assert x['t']-f.get('clearance_reference_at',onset)>=24
            assert not steady_reference(dict(f,clearance_reference_at=x['t']-20),0.,xy,width)
            streak+=1
        else:streak=0
        if streak>=2:
            return "earlier" if prior is not None else "clearance"


def main(src):
    plan()
    class Base:
        confirm_plateau=True
    for enabled in (True,False):
        w=SimpleNamespace(sides=None,side_factory=Base)
        bind(w,final_support=enabled)
        assert getattr(w.side_factory,'local_reference',False)==enabled
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='d26deec8ec427f02da91cf1d0b67fc816859e48059a062575b1d924e2f36bfd4'
    data=json.loads(src.read_text())
    decisions=[(s,replay(s)) for s in data]
    new=Counter((s['prior'],v)for s,v in decisions if s['final']and v)
    assert new==Counter({(False,'earlier'):12,(False,'clearance'):2}),new
    assert len(data)==38
    print('Historical alignment candidates before live body and load checks',new)


if __name__=='__main__':
    main(Path(sys.argv[1]))

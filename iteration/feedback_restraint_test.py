"""Reproduce last-wall recheck decisions from prior non-reserved observations."""
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import json,sys,hashlib
import numpy as np
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from feedback_wrist_response import bind,loaded_fingers


def plan():
    baseline={r['scene']:r for r in plan_for('whole-sensing')}
    rows=plan_for('whole-restraint')
    assert len(rows)==len({r['scene'] for r in rows})==len(baseline)==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for r in rows:assert r==dict(baseline[r['scene']],final_support=True)
    opts=dict(surface_checks=True,wrist_response=True,wall='repress',
              insertion='reactive',release_guard='clear',final_support=True)
    Profile(**opts)
    assert not Profile().final_support
    for ch in [dict(surface_checks=False),dict(wall='verified'),dict(wrist_response=False),
               dict(final_support=1),dict(release_guard='unwind')]:
        try:Profile(**{**opts,**ch})
        except ValueError:continue
        raise AssertionError(ch)


def main(src):
    plan()
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='5da8e992fd495e5358973235bd9e18b604549d80393f83a898fe6fdae5e5db23'
    class Base:
        confirm_plateau=True
    def view(enabled):
        w=SimpleNamespace(sides=None,side_factory=Base)
        bind(w,final_support=enabled)
        typ=w.side_factory
        return typ.__new__(typ)
    new=view(True)
    original=view(False)
    assert not hasattr(Base,'load_only') and not hasattr(type(original),'link_check')
    changed=Counter()
    for a in json.loads(src.read_text()):
        arr=np.array(a['samples'])
        c,r=a['c'],a['r']
        tick=loaded_fingers(arr,c,r)
        assert tick==a['support']
        if tick is not None:
            assert loaded_fingers(arr[:-1],c,r) is None
            for i,j,val in ((5,4,0),(3,3,np.nan),(7,0,1)):
                bad=arr.copy()
                bad[i,j]=val
                assert loaded_fingers(bad,c,r) is None
            arr[:,1:3]=arr[0,1:3]
            assert loaded_fingers(arr,c,r) is None
        spec=dict(link_support=tick,deflection=dict(weak=a['before'],
            weak_bend=a['span']<.003 or a['bend']<.0015))
        assert original.needs_retest(spec)==a['before']
        assert new.needs_retest(spec)==a['after']
        changed[a['first'],a['before'],a['after']]+=1
    assert changed==Counter({(True,False,False):210,(False,True,True):28,
                             (True,True,True):16,(True,True,False):14,
                             (False,False,False):14})
    print('Prior presses, credited first, prior request, new request',changed)


if __name__=='__main__':
    main(Path(sys.argv[1]))

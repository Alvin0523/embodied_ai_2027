"""Verify final-wall history windows independently of scored simulator events."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from feedback_wrist_response import unloading, WristCheck


def check(path):
    with np.load("out/recheck/floor.npz") as data:
        rate=float(data["rate"])
    agent=SimpleNamespace(link_check=True,load_only=True,settle_retry=True,
                          verify_unload=True)
    decisions=[]
    for r in json.loads(path.read_text()):
        v=r["decision"]
        if not v or not v["eligible"]:
            continue
        f=dict(link_support=1 if v["linked"] else None,deflection=v["info"])
        original=WristCheck.needs_retest(agent,f)
        assert bool(original)==bool(v["r15"])
        x=r["arrays"]
        a=np.column_stack([x["t"],np.array(x["shaft"])/1000.,np.array(x["load"])/1000.,
                           np.array(x["a4"])/1.e6,np.array(x["lagy"])/1000.,x["safe"]])
        d=v["dwell"]
        cue=unloading(a,0,d,rate)
        if cue:
            stale=a.copy()
            stale[0,-1]=0
            bad=a.copy()
            bad[4,3]=np.nan
            for m in [stale,bad,a[::-1],a[:-1],a[1:]]:
                assert unloading(m,0,d,rate) is None
            extra=a[-1].copy()
            extra[0]+=4
            extra[2]=np.inf
            assert unloading(np.vstack([a,extra]),0,d,rate)==cue
            f["unloading"]=cue
        revised=bool(WristCheck.needs_retest(agent,f))
        assert not (revised and v["linked"])
        assert not WristCheck.needs_retest(agent,dict(f,link_support=1))
        agent.verify_unload=False
        assert bool(WristCheck.needs_retest(agent,f))==bool(original)
        agent.verify_unload=True
        decisions.append([bool(r["outcome"]["first"]),bool(original),revised])
    y,b,a=np.array(decisions,dtype=bool).T
    before=(int((b&~y).sum()),int((b&y).sum()))
    after=(int((a&~y).sum()),int((a&y).sum()))
    print("First presses",len(y),"misses",int((~y).sum()),"warnings on misses and credits",before,after)
    assert (len(y),int(y.sum()),before,after)==(224,177,(35,5),(38,1))


if __name__=="__main__":
    check(Path(sys.argv[1]))

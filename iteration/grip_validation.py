"""Offline evaluation only. A part-height event alone can arise from tipping the part."""
import numpy as np
from confirm_watch import S,done,read,stable,lift
def folder(row):
    return next(p.parent for p in (S/row['stage']).glob(str(row['k'])+'-*/summary.json') if read(p)==row)
def candidate(r):
    if not (stable(r) and lift(r) and not r['premature']):return False
    t=r['permit']; c=r['first_close']
    if t is None or c is None:return False
    l=r['scores']['2_part_lifted_1cm']*50
    if not (r['scores']['1b_lid_stable_open']*50<=t<=c<l and l+50<=r['steps']):return False
    d=folder(r)
    with np.load(d/'trace.npz') as z:
        a=z['cmd'];p=z['pose']
    # Check the whole interval after the lift and a physical change in right-wrist height.
    return bool((a[int(l)-4:,15]<0).all() and p[-1,1,2]-p[c//4,1,2]>.1)
def select():
    choices={}
    for s in ('guarded2','guarded3'):
        rows=list(done(s).values())
        if len(rows)!=8 or any(r['premature'] for r in rows):return None
        for r in rows:choices.setdefault((r['approach'],r['pickup']),[]).append(r)
    assert all(len(v)==4 for v in choices.values())
    def rank(key):
        a=choices[key]
        return sum(map(candidate,a)),sum(map(stable,a)),key[1]=='retain1'
    k=max(choices,key=rank)
    if rank(k)[0]==0:return None
    return k

"""Measure release clearance and speed from all C57 through C65 releases independently."""
from packing_slots import *
from packing_replay import recorded
KEYS=['C65-4','C65-5','C65-6','C60-5','C62-1','C64-0','C60-4','C57-0','C61-4','C63-0']
if __name__=='__main__':
    plan=[]
    for k in KEYS:
        p,r,t,c=recorded(k)
        assert t and not r['premature'] and r['sponge_close'] is None
        plan.append(dict(key=k,mode='audit',cover_permit=True,permission=r.get('sponge_permit')))
    while alive() and not submit('A18',plan,limit=8):time.sleep(12)

"""Conservative reservation accounting for Slurm jobs with throttled GPU arrays."""
import re
from collections import defaultdict
from confirm_watch import queue,shell
def throttle(array,task):
    try:
        row=shell('scontrol','show','job','-o',task)
    except Exception:
        return None
    caps=re.findall(r'\bArrayTaskThrottle=(\d+)\b',row)
    if not caps or not all(v==caps[0] for v in caps) or ('ArrayJobId='+array+' ') not in row:return None
    return int(caps[0]) or None
def available(jobs,lookup=throttle):
    groups=defaultdict(list)
    for j in jobs:
        if j[2]=='PENDING' and 'JobHeldUser' in j[4]:continue
        groups[j[0].split('_')[0]].append(j)
    usage=0
    for array,items in groups.items():
        cap=None
        if len(items)>1 and all(j[0].startswith(array+'_') for j in items):
            pending=next((j for j in items if j[2]=='PENDING'),None)
            if pending:cap=lookup(array,pending[0])
        sizes=sorted([j[-1] for j in items],reverse=True)
        count=max(sum(j[2]!='PENDING' for j in items),cap or len(items))
        usage+=sum(sizes[:count])
    return max(0,8-usage)
def trusted_slots():
    a=queue()
    if any(j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for j in a):return 0
    return available(a)
if __name__=='__main__':
    test=[(f'1_{i}','other','RUNNING' if i<4 else 'PENDING','0','limit',1) for i in range(10)]
    assert available(test,lambda *_:4)==4
    assert available(test,lambda *_:None)==0
    assert available(test+[('42','test','RUNNING','0','n',2)],lambda *_:4)==2
    assert available(test[:3],lambda *_:4)==5
    assert available(test+[('13','held','PENDING','0','JobHeldUser',1)],lambda *_:4)==4
    print('slots',trusted_slots())

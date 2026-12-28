"""Bound account-wide usage. Only count an exact, independent afterany pair once."""
import os,re
from shared_slots import available
from confirm_watch import shell,queue
def spare(rows,deps,lookup=None):
    one={j[0] for j in rows if j[0].isdigit() and j[-1]==1 and j[2] in ('RUNNING','PENDING') and 'JobHeld' not in j[4]}
    used=set();excluded=set()
    for jid,_,state,*rest in rows:
        if jid not in one or state!='PENDING' or jid in used:continue
        m=re.fullmatch(r'afterany:(\d+)\(unfulfilled\)',deps.get(jid,''))
        if m and m[1] in one-used and m[1]!=jid:
            excluded.add(jid);used.update((jid,m[1]))
    keep=[r for r in rows if r[0] not in excluded]
    return available(keep,lookup) if lookup else available(keep)
def capacity(rows):
    deps=dict(line.split('|',1) for line in shell('squeue','-h','-r','-u',os.environ['USER'],'-o','%i|%E').splitlines())
    if not {j[0] for j in rows}.issubset(deps):return 0
    return spare(rows,deps)
if __name__=='__main__':
    a=[(str(i),'x','PENDING','','Dependency',1) for i in range(6)]
    deps={str(i):f'afterany:{i-1}(unfulfilled)' for i in [1,3,5]}
    assert spare(a,deps)==5 and spare(a,{})==2
    assert spare(a,dict(deps,**{'5':'afterany:2(unfulfilled)'}))==4
    assert spare(a,{'1':'afterany:0(unfulfilled)?afterany:2(unfulfilled)'})==2
    assert spare(a+[(f'91_{i}','job','PENDING','','',1) for i in range(16)],deps,lambda *a:2)==3
    print('Spare account reservations',capacity(queue()))

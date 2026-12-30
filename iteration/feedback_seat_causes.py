"""Tabulate false negatives using the fixed release set. No simulator, actions or learned weights."""
from pathlib import Path
from collections import Counter
import numpy as np,json
D=Path('out/recheck/dock/seating')
def groups(a):
    return (a['verified'],a['new'])
def fail(a):
    groups=Counter()
    ordered=('stale','moving','view','rise','edge','withdrawal','head','wrist','fusion','passes')
    peak=np.zeros(3)
    stable=0
    hist=[]
    for e in a['trace']:
        v=e['belief']
        if v is None:continue
        b=np.array(v)
        open=e['open']>=12 and e['angle']<=.45 and e['delta']<6.
        if open:peak=np.maximum(peak,b)
        q=[e['fresh'],open,e['valid'],(e['rise'] or 0)>0,(e['disagreement'] or 100.)<15.,(e['moved'] or 0)>.018,*list(b>.75)]
        for t,x in enumerate(q):
            if not x:break
        else:t=len(q)
        groups[ordered[t]]+=1
        hist.append((e['t'],t))
    if not groups:return 'no net',peak,[]
    def best(k):
        n=hi=0;last=-200
        for t,x in hist:
            if t!=last+4:n=0
            n=n+1 if x>=k else 0;hi=max(hi,n)
            last=t
        return hi
    lim=[best(i)for i in range(10)]
    fail=next((name for k,name in enumerate(ordered[:-1]) if lim[k+1]<4),'pass')
    return fail,peak,lim
if __name__=='__main__':
    rows=json.loads((D/'details-55.json').read_text())
    assert len(rows)==55
    for key in sorted(set(map(groups,rows))):
        select=[a for a in rows if groups(a)==key]
        stats=[fail(a)for a in select]
        print(key,len(select),dict(Counter(x[0]for x in stats)),np.round(np.median([z[1]for z in stats],axis=0),3))
        if key==(True,'hold'):
            for r,(reason,peak,lim)in zip(select,stats):
                print(r['scene'],reason,peak.round(2),lim[-7:])

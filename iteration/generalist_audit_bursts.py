"""Independent temporal grip and overlap diagnostics. No action generation."""
import numpy as np
import torch
from pathlib import Path
from generalist_audit import D,BASE,read,write,require,digest
from generalist_audit_v2 import npz
from generalist_audit_draws import CACHE
from ground_data import load

def runs(a):
    closed=a[:,15]<0
    edges=np.flatnonzero(np.diff(np.r_[False,closed,False])).reshape(-1,2)
    if not len(edges):return dict(n=0,short=0,max320=0,intervals=[])
    c,o=edges.T
    last=np.searchsorted(c,c+320)
    longest=int((last-np.arange(len(c))).max())
    widths=o-c
    return dict(n=len(c),short=int(((widths<20)&(o<len(closed))).sum()),max320=longest,
        intervals=edges.tolist(),gaps=np.diff(c).tolist(),unfinished=bool(o[-1]==len(closed)))

def train():
    path=D/'grip-bursts-train.json'
    if path.exists():return read(path)
    episodes=[]
    for r in read(CACHE/'manifest.json'):
        if r['split']!='train':continue
        _,a,q=load(int(r['episode']))
        assert r['action_hash']==digest(a)
        episodes.append(dict(episode=int(r['episode']),zero=not bool(q[0].any()),
                             prefix=runs(a[:1800]),full=runs(a)))
    assert len(episodes)==802 and sum(r['zero'] for r in episodes)==131
    result={}
    for key,zero in [('full',False),('prefix',False),('prefix',True)]:
        rows=[r[key] for r in episodes if not zero or r['zero']]
        n=sum(r['n'] for r in rows)
        short=sum(r['short'] for r in rows)
        p=np.asarray([r['max320'] for r in rows])
        result[key+('_zero' if zero else '')]=dict(episodes=len(rows),commands=n,short=short,
             p50_p90_p99_max=np.percentile(p,[50,90,99,100]).tolist(),
             at_least_eight=int((p>=8).sum()))
    write(path.name,result)
    return result

def live(r):
    folder,=BASE.glob('night-generalist-*/'+str(r['run'])+'/'+str(r['index']))
    z=npz(folder,'robot')
    trace=npz(folder,'trace')
    e=runs(trace['cmd'][:1800])
    if not e['n']:return e
    code=npz(folder,'flow')['code'][:,:,22]
    t=z['tick']
    transitions=[]
    for c,o in e['intervals']:
        for event,tick in [('close',c),('open',o)]:
            if tick>=min(len(trace['cmd']),1800):continue
            j=np.searchsorted(t,tick,side='right')-1
            previous=[(j0,tick-t[j0]) for j0 in range(max(j-3,0),j)]
            earlier=[float(code[j0,h]) for j0,h in previous if 0<=h<16]
            emitted=float(code[j,tick-t[j]])
            require((emitted>0)==(event=='close'),'inconsistent transition')
            transitions.append(dict(event=event,tick=tick,measured_at=int(t[j]),jaw=float(z['g'][j,1]),
                command=emitted,earlier=earlier,disagrees_previous=bool(earlier and ((earlier[-1]>0)!=(emitted>0)))))
    e.update(transitions=transitions,
             conflicting_refresh=sum(x['disagrees_previous'] for x in transitions))
    return e

def main():
    torch.set_num_threads(1)
    ref=train()
    print(ref)
    data={}
    stage=read(D/'stages.json')
    for key,lane in stage['stages'].items():
        for r in lane['rows']:
            label=f"{r['run']}/{r['index']}"
            m=live(r)
            data[label]=dict(scene=r['scene'],model=r['variant'],**m)
            if m['max320']>2:print(label,m['max320'],m['short'],m['n'],m['conflicting_refresh'])
    write('grip-bursts.json',dict(training=ref,models=data,
        note='Short means fewer than 20 ticks with an observed reopening before the end of the 1,800-tick preview. A burst counts distinct close commands in a 320-tick sliding interval. Earlier predictions for the same future tick are unexecuted model forecasts.'))
if __name__=='__main__':main()

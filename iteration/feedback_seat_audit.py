"""Frozen multiview approvals aligned to the prior recorded live control events."""
from feedback_seat_live import decision,D,np
import json
from pathlib import Path
from collections import Counter

def audit():
    sets=[json.loads((D/(k+'-dev.json')).read_text()) for k in ('head','hand','fusion')]
    rows={d['key']:d for d in json.loads((D/'list.json').read_text())}
    results=[]
    for r in zip(*sets):
        key=r[0]['key']; assert all(q['key']==key for q in r)
        u=rows[key];f=Path(u['path']);s=json.loads(f.read_text())
        handoff=json.loads(f.with_name('handoff.json').read_text())
        z=dict(np.load(D/(key+'.npz')))
        events={e['elapsed']:e for e in handoff['seat_events']}
        pp={t:v for t,v in zip(r[0]['step'],np.stack([np.array(q['series']).mean(0) for q in r],1))}
        valid=0;reached=None;cause=None;prior=None;initial=0;baseline=None;opened=0
        for line in handoff['finish']:
            t=int(line[0]+s.get('dock_ticks',0)-u['release'])
            if t<0:continue
            if u['permit'] is not None and t+u['release']>u['permit']:break
            if t//4>=len(z['state']):
                x,y,h,angle=0.,0.,0.,line[1]
            else:_,x,y,h,angle=z['state'][t//4]
            opened=opened+1 if angle<.6 else 0
            e=events.get(t)
            ordinary=bool(e and e['accepted'])
            v=pp.get(t) if 100<=t<=244 else None
            classic,pred=decision(e,ordinary,v,[x,y,h],angle,True)
            clean=opened>=12 and line[5]<6.
            if prior is None or prior+4!=t:valid=initial=0
            prior=t
            valid=valid+1 if clean and (classic or pred) else 0
            initial=initial+1 if clean and ordinary else 0
            if valid>=4 and reached is None:
                reached=t+u['release'];cause='edge' if classic else 'model'
            if initial>=4 and baseline is None:baseline=t+u['release']
        def outcome(tick):
            if tick is None:return 'hold'
            return 'pass' if s['verified_pack'] and tick/50>=u['pack'] else 'unsafe'
        results.append(dict(key=key,src=str(f),group=u['group'],verified=s['verified_pack'],old=outcome(u['permit']),
                 reconstructed=baseline,new=outcome(reached),tick=reached,cause=cause))
        if baseline!=u['permit']:print('MISMATCH',f,baseline,u['permit'])
    (D/'switch.json').write_text(json.dumps(results,indent=2))
    for group in sorted({r['group'] for r in results}):
        g=[r for r in results if r['group']==group]
        print(group,Counter((r['verified'],r['old'],r['new']) for r in g))
    print('changes',[('/'.join(r['src'].split('/')[-3:-1]),r['old'],r['new']) for r in results if r['old']!=r['new']])
if __name__=='__main__':audit()

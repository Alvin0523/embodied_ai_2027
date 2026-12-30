"""Archive support check. Permissions must precede all score lookups."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from collections import Counter
import json
from pathlib import Path
import numpy as np
import cv2
from hybrid_confirm import ConfirmSeat,confirmed
from hybrid_sponge_seat_check import source,frames,observe,D,compact,image


def sim(row):
    p=Path(row['path']);start=row['tick']
    with np.load(p.with_name('robot.npz'))as z:
        q,g=z['q'],z['g']
        _,base=observe(q,z['p'],z['r'])
    track=SimpleNamespace(base=None)
    seat=ConfirmSeat(track)
    permit=[None,None,None]; ready=[0]*3
    opened=0;old=None;steps=0;extra=[]
    for e,state,rgb in frames(p,start,range(4,245,4)):
        steps+=1
        j=(start+e)//4
        track.base=base[j]
        angle=float(g[j,1])
        opened=opened+1 if angle<.6 else 0
        img=compact(image(rgb))[26:60,25:62].astype('f')
        delta=float(np.abs(img-old).mean()) if old is not None else 255.
        old=img
        ok=seat.update(rgb,state,angle,e)
        if seat.supplement:extra.append(e)
        for k,result in enumerate((seat.ordinary or seat.extra,ok,seat.supplement)):
            ready[k]=ready[k]+1 if result and opened>=12 and delta<6. else 0
            if permit[k] is None and ready[k]>=4:permit[k]=e
    outcomes=['none' if v is None else 'supported' if row['pack'] and row['pack']<=(start+v)/50 else 'unsupported' for v in permit]
    return dict(path=str(p),tick=start,pack=row['pack'],steps=steps,permit=permit,outcomes=outcomes,votes=extra)


def live(rows):
    for p in sorted(D.parent.glob('hybrid/*/*/*/summary.json')):
        if str(p)in rows:continue
        m=json.loads(p.read_text())
        if m.get('release') is None:continue
        rows[str(p)]=dict(path=str(p),tick=m['release'],pack=m['events'].get('3_part_in_box_stable'))
    return list(rows.values())


def main():
    cv2.setNumThreads(1)
    cases={r['path']:r for r in source()}
    rows=live(cases)
    later=rows[59:]
    for r in later:
        p=Path(r['path'])
        e=json.loads(p.with_name('handoff.json').read_text())['seat_events']
        hits=[v['elapsed']for i,v in enumerate(e)if confirmed(e[:i+1])]
        print(p.parent,'live supplementary votes',hits,flush=True)
    with ThreadPoolExecutor(max_workers=3)as pool:
        res=[]
        for r in pool.map(sim,later+rows[:59]):
            res.append(r)
            if r['votes'] or r['permit'][1]!=r['permit'][0] or 'unsupported'in r['outcomes'] or r['path']in {z['path']for z in later}:
                print('replay',r['path'],r['pack'],r['permit'],r['outcomes'],flush=True)
    (D/'confirm-replay.json').write_text(json.dumps(res,indent=2))
    print('runs',len(res),sum(bool(r['pack'])for r in res))
    for k in range(3):print(k,Counter(r['outcomes'][k] for r in res))
    assert not any('unsupported' in r['outcomes'] for r in res)


if __name__=='__main__':main()

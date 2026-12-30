"""Development replay only. Compare permissions after prediction on archived releases."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json
from pathlib import Path

import cv2
import numpy as np

from hybrid_sponge_seat import RegisteredSeat,sample,certify
from hybrid_sponge import D
from night_chain_probe import frames
from g1_world_codec import observe
from finish_pack import compact,image


def source():
    rows=json.loads((D.parent/'night-chain-angle/release-list.json').read_text())
    rows+=json.loads((D.parent/'night-chain-shape/independent.json').read_text())
    ids=['restore-a/97059/0','restore-a/97059/2','restore-a/97059/3','guided-a/97167/1']
    for p in ids:
        f=D.parent/'hybrid'/p/'summary.json'
        d=json.loads(f.read_text())
        rows.append(dict(path=str(f),scene=d['scene'],tick=d['release'],pack=d['events'].get('3_part_in_box_stable')))
    return [dict(r,idx=i) for i,r in enumerate(rows)]


def cache():
    for row in source():
        path=D/'box'/('%03d.npz'%row['idx'])
        if not path.exists():continue
        z=np.load(path);items=[];last=-4;ready=0
        for a,im in zip(z['states'],z['images']):
            e=a[14];v=sample(a,im,a[16])
            if last+4!=e or v is None or a[15]>.45:items=[];ready=0
            last=e
            if v is None or a[15]>.45 or e<20:continue
            items=items[-15:]+[v]
            ok=92<=e<=240 and certify(items)
            ready=ready+1 if ok else 0
            if ready>=4:
                print('cached',row['idx'],row['scene'],e,row['pack']);break


def replay(row):
    p=Path(row['path']);start=row['tick']
    z=dict(np.load(p.with_name('robot.npz')))
    _,base=observe(z['q'],z['p'],z['r'])
    track=SimpleNamespace(base=None)
    seat=RegisteredSeat(track)
    permit=[None,None,None]
    ready=[0]*3
    opened=0;old=None;steps=0;extra=[]
    for e,q,rgb in frames(p,start,range(4,245,4)):
        steps+=1
        j=(start+e)//4
        track.base=base[j]
        g=float(z['g'][j,1])
        opened=opened+1 if g<.6 else 0
        img=compact(image(rgb))[26:60,25:62].astype('f')
        delta=float(np.abs(img-old).mean()) if old is not None else 255.
        old=img
        ok=seat.update(rgb,q,g,e)
        if seat.extra:extra.append(e)
        for k,result in enumerate((seat.ordinary,ok,seat.extra)):
            ready[k]=ready[k]+1 if result and opened>=12 and delta<6 else 0
            if permit[k] is None and ready[k]>=4:permit[k]=e
    outcomes=['none' if v is None else 'supported' if row['pack'] and row['pack']<=(start+v)/50 else 'unsupported' for v in permit]
    return dict(row,steps=steps,permit=permit,outcomes=outcomes,lost=seat.lost,registered_votes=extra)


def main():
    cv2.setNumThreads(1)
    from collections import Counter
    cache()
    rows=source()
    with ThreadPoolExecutor(max_workers=3) as pool:
        res=[]
        for r in pool.map(replay,rows):
            res.append(r)
            if r['registered_votes'] or r['permit'][1]!=r['permit'][0] or 'unsupported' in r['outcomes']:
                print('replay',r['idx'],r['scene'],r['pack'],r['permit'],r['outcomes'],flush=True)
    (D/'seat-replay.json').write_text(json.dumps(res,indent=2))
    print('runs',len(res),sum(bool(r['pack'])for r in res))
    for k in range(3):print(k,Counter(r['outcomes'][k] for r in res))


if __name__=='__main__':main()

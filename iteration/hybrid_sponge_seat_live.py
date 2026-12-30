"""Compare inherited and additional seat votes on future, uninspected archives."""
import numpy as np
import json
import cv2

from hybrid_sponge_seat_check import frames,source,compact,image,observe,RegisteredSeat,SimpleNamespace,D
from packing_continuity import ContinuousSeat


def replay(p,start):
    z=dict(np.load(p.with_name('robot.npz')))
    _,base=observe(z['q'],z['p'],z['r'])
    track=SimpleNamespace(base=None)
    seat=RegisteredSeat(track)
    first=ContinuousSeat()
    permission=[None]*4
    ready=[0]*4
    opened=0;old=None;steps=0;trace=[]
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
        legacy=first.update(rgb,q,g,e)
        for k,result in enumerate((legacy,seat.ordinary,ok,seat.extra)):
            ready[k]=ready[k]+1 if result and opened>=12 and delta<6 else 0
            if permission[k] is None and ready[k]>=4:permission[k]=e
        trace.append(dict(elapsed=e,legacy=legacy,angle=seat.ordinary,extra=seat.extra,
                         opening=g,ready=list(ready),delta=delta))
    return dict(steps=steps,permit=permission,lost=seat.lost,trace=trace,events=seat.events,
                texture=seat.log,legacy=first.log)


def check(key):
    p=D.parent/'hybrid'/key/'summary.json'
    m=json.loads(p.read_text())
    if m['release'] is None:return
    result=replay(p,m['release'])
    packed=m['events'].get('3_part_in_box_stable')
    status=['none' if x is None else ('supported' if packed and packed<=(x+m['release'])/50
                                      else 'unsafe')for x in result['permit']]
    elapsed=None if m['sponge_permit'] is None else m['sponge_permit']-m['release']
    result.update(scene=m['scene'],pack=packed,source=str(p),observed=elapsed,
                  release=m['release'],status=status)
    def encode(a):
        if isinstance(a,np.generic):return a.item()
        raise TypeError
    file=D/('live-'+key.replace('/','-')+'.json')
    file.write_text(json.dumps(result,default=encode))
    print(key,packed,elapsed,result['permit'],status,'Lost',result['lost'],flush=True)
    if elapsed:
        d=[x for x in result['events']if x['elapsed']<=elapsed]
        if d:print('at decision', d[-1],flush=True)
    return result


if __name__=='__main__':
    import sys
    cv2.setNumThreads(1)
    for key in sys.argv[1:]:check(key)

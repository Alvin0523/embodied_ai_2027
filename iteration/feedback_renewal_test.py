"""Replay visual decisions from saved public camera summaries, without using scores as input."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from feedback_seat_live import MultiSeat,renewed,six_views

class Recorded:
    def __init__(self,events):
        self.events=[]
        self.seen={x['elapsed']:x for x in events}
        self.lost=False
        self.ordinary=False
    def update(self,rgb,q,angle,elapsed):
        if elapsed in self.seen:self.events.append(self.seen[elapsed])
        return self.ordinary

def inspect(path,enabled=True):
    h=json.loads((path/'handoff.json').read_text())
    a=h['seat_multiview']
    g=MultiSeat.__new__(MultiSeat)
    g.old=Recorded(h['seat_events'])
    g.audit=[]
    g.corroborate=True
    g.watch=True
    g.recheck=None
    g.renewal=enabled
    ready=0
    first=None
    hits=[]
    opened=0
    for r,frame in zip(a,h['finish']):
        t,angle,_,_,_,delta=frame[:6]
        opened=opened+1 if angle<.6 else 0
        g.old.ordinary=r['ordinary']
        g.belief=r['scores']
        g.shift=r['displacement']
        g.fresh=r['fresh']
        good=g.update(None,None,angle,r['elapsed'])
        if g.audit[-1].get('renewed'):hits.append(r['elapsed'])
        ready=ready+1 if (good and opened>=12 and delta<6.) else 0
        if ready>=4:
            first=t
            break
    return hits,first

def check():
    h=Path('out/recheck/hybrid')
    for k in ('whole-client/101426/19','whole-client/101426/2','whole-client/101426/13'):
        d=h/k
        info=json.loads((d/'summary.json').read_text())
        off=inspect(d,False)
        new=inspect(d)
        assert off[1]==info['sponge_permit']
        if k.endswith('/19'):
            assert off[1] is None and new==([380],1300)
            assert new[1]>info['events']['3_part_in_box_stable']*50.
        else:assert off==new
        print(k,off,new)
    sample=dict(classic=True,fresh=True,scores=[.76,.54,.96],displacement=[.0,.0,.06],elapsed=400)
    edge=dict(edge=True,centered=True,elapsed=400,rise=.06,disagreement=3.)
    assert renewed(sample,edge,0.)
    for changed in [dict(fresh=False),dict(classic=False),dict(scores=None),dict(scores=[.9,.36,.95]),
                    dict(scores=[.87,.72,np.nan]),dict(displacement=[0.,0.,.01])]:
        assert not renewed(dict(sample,**changed),edge,0.)
    for changed in [dict(edge=False),dict(centered=False),dict(elapsed=396),dict(disagreement=11.),dict(fallback=True)]:
        assert not renewed(sample,dict(edge,**changed),0.)
    assert not renewed(sample,edge,.9)
    valid=[dict(recovered_view=True,elapsed=t) for t in range(400,424,4)]
    assert six_views(valid) and not six_views(valid[:-1])
    valid[3]['elapsed']-=4
    assert not six_views(valid)
    print('Reacquisition guards passed.')
if __name__=='__main__':check()

"""Conservative public-camera supplement to RegisteredSeat.

A reflective disc can present multiple dark patches. A small dark centroid
near a sustained circular rim, corroborated by both the neighboring tray and
sidewall, provides an alternative to the single elongated handle signature.
All original permissions, loss vetoes, and motion controls remain in force.
"""
import numpy as np
from hybrid_sponge_seat import RegisteredSeat,install as register


def confirmed(events):
    if len(events)<16:return False
    tail=events[-16:]
    t=tail[-1]['elapsed']
    if not 104<=t<=240:return False
    for i,e in enumerate(tail):
        if (e['elapsed']!=t-4*(15-i) or 'measurement' not in e or not e['edge']
                or not e['centered'] or e['rise']<.08 or e['disagreement']>8):return False
    a=np.array([e['measurement']for e in tail])
    if not np.isfinite(a).all():return False
    rise,shift,dx,dy,minor,major,mass,coverage,radius,gap,wall,match,*_=np.median(a,axis=0)
    p=a[:,-2:]
    drift=np.linalg.norm(p-np.median(p,axis=0),axis=1)
    if not (gap<10. and wall>.50 and match>.65 and np.median(drift)<.004
            and np.sum(drift<.010)>=14 and drift[-1]<.010):return False
    # Strong radial support and a distributed but centered footprint must be
    # present together. Neither an empty tray nor a bright rim alone qualifies.
    return bool(abs(shift)<6 and radius<12. and 6.<minor<15. and 10.<major<24.
                and 50.<mass<240. and .014<coverage<.08 and a[-1,8]<14.)


class ConfirmSeat(RegisteredSeat):
    def update(self,rgb,q,angle,elapsed):
        normal=super().update(rgb,q,angle,elapsed)
        self.supplement=False
        if not self.lost and self.events and self.events[-1]['elapsed']==elapsed:
            self.supplement=confirmed(self.events)
            self.events[-1].update(distributed=self.supplement,accepted=normal or self.supplement)
        return normal or self.supplement


def install(policy,variant='confirm'):
    if variant!='confirm':raise ValueError(variant)
    sponge=register(policy,'registered')
    f=policy.finish
    if f.allow_tick is None:
        f.seat=ConfirmSeat(f._hybrid_track)
    return sponge

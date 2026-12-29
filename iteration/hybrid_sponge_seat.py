"""Supplementary visual seat check after a measured old-part release.

Reuses AngleSeat for its original decision and continuity veto. The supplemental
test estimates a tray position from side-wall colour and the neighbouring tray,
then tests the independent dark-handle footprint there. This is monocular
evidence, not a measurement of support contact. All operands are public images,
finger and joint positions, or a frame reconstructed from public wrist sensors.
"""
from collections import deque
import cv2
import numpy as np
from hybrid_sponge import install as guided
from hybrid_sponge_box import read_case
from hybrid_sponge_texture import locate as footprint
from night_chain_angle_policy import AngleSeat


def sample(row, image, rise):
    v=footprint(row,image)
    if v is None:return
    # desk() returns an offset along the visible tray edge in rectified pixels.
    state=np.r_[rise,row[9],*v]
    if np.isfinite(state).all():return state


def certify(data):
    """One continuous window of views after withdrawal, before any transit."""
    a=np.asarray(data)
    if len(a)!=16:return False
    rise,shift,dx,dy,minor,major,mass,coverage,radius,gap,wall,match,*_=np.median(a,axis=0)
    # Restrict this second route to clearly visible and motionless handles.
    points=a[:,-2:]
    drift=np.linalg.norm(points-np.median(points,axis=0),axis=1)
    if not (rise>.06 and np.min(a[:,0])>.04 and drift.max()<.010 and
            np.median(drift)<.004 and gap<10. and wall>.50 and match>.65):
        return False
    if not (1.<minor<6. and 6.<major<16. and major/minor>1.8 and 24.<mass<150.):
        return False
    # An anomalously far-left choice of the detected rim sometimes puts a
    # bright foreground silhouette to the right of the selected box centre.
    # Permit this disagreement only if both independent anchors support it.
    direct=abs(shift)<6. and radius<17.5 and abs(dy)<14.
    displaced=shift>10.5 and radius<22.75 and abs(dy)<12.25 and major/minor>2.
    return bool(direct or displaced)


class RegisteredSeat(AngleSeat):
    def __init__(self,track):
        super().__init__()
        self.track=track
        self.confirm=deque(maxlen=16)
        self.ordinary=False
        self.extra=False

    def update(self,rgb,q,angle,elapsed):
        self.ordinary=bool(super().update(rgb,q,angle,elapsed))
        self.extra=False
        # AngleSeat only writes 'seat' events for fresh, valid, unoccluded
        # patches that still satisfy continuity after the hand opened.
        if (self.lost or angle>.45 or elapsed>240 or not self.events
                or self.events[-1]['elapsed']!=elapsed):
            self.confirm.clear()
            return self.ordinary
        if self.confirm and self.confirm[-1][0]+4!=elapsed:self.confirm.clear()
        im=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        measured=read_case(im,q,self.track.base,self.other)
        hit=None if measured is None else sample(*measured,self.window[-1][1])
        if hit is None:
            self.confirm.clear()
            return self.ordinary
        self.confirm.append((elapsed,hit))
        self.extra=bool(elapsed>=92 and certify([v for _,v in self.confirm]))
        self.events[-1].update(ordinary=self.ordinary,registered=self.extra,
                               accepted=self.ordinary or self.extra,
                               views=len(self.confirm),measurement=hit.tolist())
        return self.ordinary or self.extra


def install(policy,variant='registered'):
    if variant!='registered':raise ValueError(variant)
    f=policy.finish
    sponge=guided(policy,'guided')
    if f.allow_tick is None:f.seat=RegisteredSeat(f._hybrid_track)
    return sponge

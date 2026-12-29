"""One bounded lateral action in the free approach to the last wall.

During collection the exploration draw is supplied before any simulator call.
The frozen policy only sees local feedback. Both use the same contact limits.
"""
import numpy as np

FEATURES=('bias','shoulder_reserve','height_error','hand_load','tangent_error')


def context(side,p,sample):
    angle=side.obs_joint
    edge=min(.299-angle,angle+2.917)
    gap=float(side.height-p[2])
    offset=float((side.center-p[:2])@side.tangent)
    x=np.array([1.,(edge-.13)/.15,gap/.014,(sample['angle']-1.16)/.040,offset/.008])
    if not np.isfinite(x).all():raise ValueError('invalid contact observation')
    return np.clip(x,-1.,1.)


def select(weights,x):
    a=np.asarray(weights,float)
    assert a.shape==x.shape==(len(FEATURES),) and np.isfinite(a).all()
    # The unchanged approach is the default at zero advantage.
    return bool(float(a@x)>0.)


def bind(wipe,*,draw=None,weights=None):
    """Install once, before a side exists. Never alter the first three holds."""
    if hasattr(wipe,'choice_bound'):return
    assert (draw is None)!=(weights is None)
    if draw is not None:assert type(draw)==int and draw in (0,1)
    from feedback_contact_control import Travel
    assert issubclass(wipe.side_factory,Travel) and wipe.sides is None
    base=wipe.side_factory
    class Decision(base):
        def moving(self,p,sample,normal):
            # Called only for retained, aligned free motion toward Y+.
            if not super().moving(p,sample,normal):return False
            f=self.faces[-1]
            assert f['face']=='y_pos' and self.phase=='approach'
            if 'lateral_choice'not in f:
                x=context(self,p,sample)
                applied=select(weights,x) if draw is None else bool(draw)
                f['lateral_choice']=dict(tick=int(sample['tick']),state=x.tolist(),
                    action=int(applied),probability=.5 if draw is not None else 1.)
            return bool(f['lateral_choice']['action'])
    wipe.side_factory=Decision
    wipe.choice_bound=True

"""Camera-based transfer to final placement after a confirmed pickup."""
from rim_track import Tracker
from rim_policy import Rim,RimRelease,torch,np,encode
class VisualFinish(Rim):
    def __init__(self,coordinated,higher):
        super().__init__(coordinated,higher)
        self.tracker=Tracker()
        self.active=False
        self.rotation='dual-'+self.rotation
    def correct(self,rgb,q,cmd,y,vel,prob):
        center=self.tracker.update(rgb,q)
        # Before transfer keep the trained carry policy moving. Never let a stale
        # point or a transient view enable release.
        if center is None:
            if self.active:
                prev=encode(cmd[-1:],None,'absolute6')[0]
                y[:,3:6]=prev[3:6];y[:,12:18]=prev[12:18]
                vel.zero_()
            self.history.clear()
            return 0.
        self.active=True
        row=self.tracker.log[-1]
        v=super().correct(rgb,q,cmd,y,vel,prob,tracked=(center,None,row[7]+2.,True))
        # The auxiliary match alone can bring the box into view, but require
        # recent direct rim confirmation or strong independent matching to open.
        support=all((t[0] or t[7]>.54) and t[4] for t in self.tracker.log[-3:])
        return v if support else 0.

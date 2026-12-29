"""Additional head-camera templates. Require stronger similarity and more still frames for them."""
from settled_lid import SettledEvidence,region,deque,np
from lid_guard import visual
from pathlib import Path
class MoreViews(SettledEvidence):
    def __init__(self):
        super().__init__()
        self.bank=np.load(Path('out/finish/lid/prototypes.npy'))
        self.recent=deque(maxlen=36)
        self.audit=[]
    def update(self,rgb):
        v=visual(rgb)
        original=float((self.prototypes@v).max())
        extra=float((self.bank@v).max())
        highest=max(original,extra)
        _,normal=super().check(original,region(rgb))
        self.recent.append(highest)
        more=bool(len(self.recent)==36 and min(self.recent)>.74 and np.mean(self.recent)>.81 and self.quiet>=16 and self.repeat==0)
        more=more and self.settled_now()
        if more:self.enabled=True
        self.audit.append([original,extra,int(normal),int(more)])
        return highest,self.enabled

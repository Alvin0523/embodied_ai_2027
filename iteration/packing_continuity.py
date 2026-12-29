"""Fail closed on a prolonged gap in the tray track during a single release.
A new episode owns a fresh instance. No outcome or scene ID is an input.
"""
from seat_guard import Seated
class ContinuousSeat(Seated):
    def __init__(self,observe_only=False):
        super().__init__()
        self.last_seen=None
        self.lost=False
        self.observe_only=observe_only
    def vote(self,patch,angle,elapsed):
        was=len(self.log)
        ok=super().vote(patch,angle,elapsed)
        if self.last_seen is not None and elapsed-self.last_seen>50:
            self.lost=True
        if len(self.log)>was:self.last_seen=elapsed
        return ok and not self.lost and not self.observe_only

def final_wrist_sample(enabled,missing,consecutive,wrist):
    # A fresh wrist measurement must still pass the full position, velocity,
    # contact and prior stability checks in Sponge.act on this same step.
    return enabled and missing==8 and consecutive==1 and wrist is not None

def check():
    import json,numpy as np
    from pathlib import Path
    tile=np.zeros((127,127,3),np.uint8);tile[::2,:,:]=255
    patch=(tile,np.zeros(2),0.)
    g=ContinuousSeat()
    assert all(not g.vote(patch,0.,t) for t in range(20,92,4))
    assert g.vote(patch,0.,92)
    for t in range(96,156,4):assert not g.vote(None,0.,t)
    assert not any(g.vote(patch,0.,t) for t in range(156,300,4)) and g.lost
    g=ContinuousSeat(True)
    assert not any(g.vote(patch,0.,t) for t in range(20,180,4))
    for active in (True,False):
        for n in (7,8,9):
            for count in (0,1):
                for wrist in (None,(53,49,690)):
                    assert final_wrist_sample(active,n,count,wrist)==(active and n==8 and count==1 and wrist is not None)
    data=[]
    for p in sorted(Path('out/approach-study/confirm').glob('guardedC*/*/summary.json')):
        r=json.loads(p.read_text())
        if not r.get('sponge_permit') or int(r['stage'][-2:])>65:continue
        arr=np.load(p.parent/'seat-evidence.npy')
        g=ContinuousSeat()
        for t in range(20,r['sponge_permit']-r['release_tick']+1,4):
            g.vote(patch if t in arr[:,0] else None,0.,t)
        data.append((r['scene_seed'],r['premature_sponge'],g.lost))
    print('Recorded approval timing, seed, early, veto',data)
    assert len(data)==3 and all(b==lost for _,b,lost in data)
if __name__=='__main__':check()

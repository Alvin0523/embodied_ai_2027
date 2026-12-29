"""Reset a failed sponge grasp once, before transfer, with an empty-jaw check."""
import numpy as np

def empty(samples):
    if len(samples)<6 or any(s['state']=='held' for s in samples):
        return False
    tail=samples[-4:]
    if any(b['tick']-a['tick']!=4 for a,b in zip(tail,tail[1:])):
        return False
    # Existing SpongeHold supports only readings below 1.665 rad. Require a
    # margin and fresh wrist RGB evidence that the pad has slipped away.
    if not all(1.665<=s['angle']<=1.74 and s['fresh'] for s in tail):return False
    if sum(s['angle']>=1.68 for s in tail)<3:return False
    def area(s):
        return 0.0 if s['detection'] is None else float(s['detection'][2])
    best=max((area(x) for x in samples[:-3] if x['fresh']), default=0.)
    return (sum(s['aligned'] is False for s in tail)>=3 or
            (best>0 and max(map(area,tail[-2:])) < .6*best))

class Retry:
    def __init__(self):
        self.opening=None
        self.log=[]
        self.attempts=[]
        self.stable=0

    def intervene(self,c,obs,t):
        p=c.p
        f=p.finish
        if c.block is not None or c.wipe is not None:return
        if self.opening is None:
            if not (c.confirmed and f.allow_tick is not None and f.close_tick is not None
                    and not f.seat.lost and p.release_tick<f.allow_tick<=f.close_tick
                    and c.gate and not self.attempts and c.anchor.grips==2 and
                    0<t-f.close_tick<=124 and empty(c.gate.samples)):
                return
            self.attempts.append(dict(close=f.close_tick,end=t,samples=list(c.gate.samples)))
            self.opening=t
            self.log.append(dict(tick=t,op='empty_reopen'))
            print('Confirmed empty jaw, reopen',t,flush=True)
        # No motion toward a new object until actual reopening is verified.
        g=float(obs['gripper_pos'][1])
        self.stable=self.stable+1 if g<.40 else 0
        if self.stable>=3:
            from hybrid_sponge import install
            f.close=0
            f.close_tick=None
            install(p,'guided')
            c.anchor.grips=1
            c.anchor.last=False
            c.gate=None
            c.prev=None
            self.opening=None
            self.log.append(dict(tick=t,op='reacquire'))
            print('Measured jaw open, reacquire',t,flush=True)
            return
        if t-self.opening>80:return c.stop(t,'reopen not observed')
        import torch
        # This command uses the last public 19D echo. Both wrists and the
        # other gripper stay put. Send zero velocity in the legacy 20D API.
        a=np.zeros((4,20),np.float32)
        a[:,:16]=obs['actions'][:16]
        a[:,15]=1.
        p.cmd.append(torch.from_numpy(a.copy()))
        p.trace.append((a.copy(),None,None))
        p.guard_log.append((t,0.,0))
        c.cmd.append(a)
        c.history.append((g,float(obs['eef_pos'][1,2])))
        return a

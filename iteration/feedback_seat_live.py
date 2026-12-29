"""Visual handoff using public synchronized cameras and the measured release frame."""
from collections import deque
from feedback_verifier import D,Verifier,observation,grasp_position,view,torch,np
from g1_world_codec import observe
from ground_data import CAMS

def decision(event,ordinary,belief,displacement,angle,valid):
    if not event or not valid or angle>.45 or not np.isfinite(angle):return False,False
    # A centered highlight without visible rim support has caused false
    # handoffs. Geometric approvals need a visible tray edge in this variant.
    classic=bool(ordinary and event['edge'])
    # A second path requires agreement across nine models, measured
    # finger opening and withdrawal, plus a continuously tracked tray.
    learned=bool(belief is not None and np.isfinite(belief).all() and min(belief)>.75
          and np.isfinite(displacement).all() and displacement[2]>.018
          and event['disagreement']<15. and event['rise']>0)
    return classic,learned

def deteriorating(recent):
    # Three heads (head-camera, wrist-camera and fusion). Do not equate
    # them with three independent views. Require synchronized fresh data.
    if len(recent)!=4 or not all(x.get('fresh') and x.get('classic') and
               x.get('scores') is not None for x in recent):return False
    v=np.asarray([x['scores'] for x in recent],float)
    return bool(v.shape==(4,3) and np.isfinite(v).all() and
           np.all(np.diff([x['elapsed']for x in recent])==4) and
           np.all(np.diff(v,axis=0)<0.) and np.all(v[0]-v[-1]>.05))

def renewed(evidence,event,angle):
    """A second camera agreement after a temporary simultaneous decline."""
    if not (event and evidence.get('fresh') and evidence.get('classic') and event.get('edge')
            and event.get('centered') and not event.get('fallback',False)
            and event.get('elapsed')==evidence.get('elapsed') and abs(angle)<.45):return False
    scores=evidence.get('scores')
    shift=evidence.get('displacement')
    return bool(scores is not None and len(scores)==3 and shift is not None and len(shift)==3
                  and np.isfinite(np.r_[scores,shift,angle]).all() and
                  event.get('disagreement',np.inf)<8. and event.get('rise',0.)>.035
                  and shift[2]>.035 and min(np.asarray(scores)-[.72,.40,.92])>0.)

def six_views(history):
    if len(history)<6:return False
    a=history[-6:]
    return bool(all(r.get('recovered_view',False) for r in a)
                and np.all(np.diff([r['elapsed']for r in a])==4))

def close_view(event,evidence,angle,stable):
    """Require new, mutually consistent images even after the ordinary horizon."""
    if not (event and evidence.get('classic') and evidence.get('fresh') and stable
            and event.get('edge') and event.get('centered') and not event.get('fallback',False)
            and abs(angle)<.45 and event.get('elapsed')==evidence.get('elapsed')
            and evidence['elapsed']>476 and 0<=event.get('disagreement',np.inf)<4.
            and event.get('rise',0.)>.060):return False
    x=evidence.get('scores')
    z=evidence.get('displacement')
    return bool(x is not None and len(x)==3 and z is not None and len(z)==3
            and np.isfinite(np.r_[x,z,event['rise'],angle]).all() and z[2]>.060
            and np.all(np.asarray(x)>[.95,.30,.975]))


def twelve_views(history):
    a=history[-12:]
    return bool(len(a)==12 and all(r.get('close_view',False) for r in a)
                and np.all(np.diff([r['elapsed'] for r in a])==4))


class Rebound:
    """Check for a newly unobstructed view after a simultaneous decline.

    Use a fixed reference, then a disjoint moving window. Neither elapsed
    time by itself nor the image model by itself can release this veto.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.reference = []
        self.window = deque(maxlen=12)
        self.support = 0

    def vote(self, event, evidence, angle, stable):
        t = evidence["elapsed"]
        if self.previous != t-4:
            self.reset()
        x, z = evidence.get("scores"), evidence.get("displacement")
        if not (event and event.get("elapsed") == t and t <= 956
                and stable and abs(angle) < .45 and evidence.get("fresh")
                and evidence.get("classic") and event.get("edge")
                and event.get("centered") and not event.get("fallback", False)
                and 0 <= event.get("disagreement", np.inf) < 4.
                and event.get("rise", 0.) > .060 and z is not None and len(z) == 3
                and z[2] > .060 and x is not None and len(x) == 3
                and np.isfinite([*x, *z, angle, event["rise"]]).all()):
            self.reset()
            return False
        self.previous = t
        if len(self.reference) < 6:
            self.reference.append(float(x[1]))
            return False
        self.window.append(tuple(x))
        if len(self.window) < 12:
            return False
        a = np.asarray(self.window)
        if self.support:
            # Keep four new camera votes above the absolute thresholds.
            # Test recovery from obstruction once per candidate window.
            self.support -= 1
            if np.all(a[-1] > [.90, .25, .975]):
                return True
            self.reset()
            return False
        if (np.all(a > [.90, .25, .975]) and a[:, 0].mean() > .95
                and a[:, 1].min() > np.mean(self.reference) + .15):
            self.support = 4
        return False


class MultiSeat:
    def __init__(self,old,corroborate=False):
        self.corroborate=corroborate
        self.old=old
        self.models={}
        self.audit=[]
        self.frames=deque(maxlen=15)
        self.previous=None
        self.belief=None
        self.shift=None
        self.fresh=False
        self.ref=None
        self.ticks=0
        self.watch=False
        self.renewal=False
        self.check_late=False
        self.rebound=None
        self.stable_frame=False
        self.recheck=None
        for kind in ('head','hand','fusion'):
            self.models[kind]=[]
            for seed in [7,23,47]:
                a=torch.load(D/(kind+'-'+str(seed)+'.pt'),map_location='cpu',weights_only=True)
                assert len(a['train'])==92 and a['kind']==kind and a['seed']==seed
                model=Verifier(kind)
                model.load_state_dict(a['net'])
                self.models[kind].append(model.eval())

    def __getattr__(self,name):
        return getattr(self.old,name)

    @torch.inference_mode()
    def observe(self,obs):
        self.ticks+=1
        self.belief=None
        self.fresh=False
        horizon=120 if self.watch else (66 if self.corroborate else 62)
        if self.renewal and (self.recheck is not None or getattr(self,'extended',False)):horizon=240
        if self.ticks>horizon:return
        q=obs['joint_pos']
        _,b=observe(q,obs['eef_pos'],obs['eef_quat'])
        if self.ref is None:self.ref=grasp_position(q,b)
        head,hand=obs[CAMS[0]],obs[CAMS[2]]
        small=hand[::6,::6].copy()
        self.fresh=bool(np.ptp(small)>0 and self.previous is not None and not np.array_equal(small,self.previous))
        self.previous=small
        a,b,self.shift=view(head,hand,q,b,self.ref)
        self.frames.append(observation(a,b))
        if self.ticks<26 or not self.fresh:return
        x=torch.from_numpy(np.stack([self.frames[-1],self.frames[-7],self.frames[-15]])[None])
        self.belief=[float(torch.stack([model(x).sigmoid() for model in group]).mean()) for group in self.models.values()]

    def update(self,rgb,q,angle,elapsed):
        old=self.old.update(rgb,q,angle,elapsed)
        last=self.old.events[-1] if self.old.events and self.old.events[-1]['elapsed']==elapsed else None
        classic,learned=decision(last,old,self.belief if self.fresh else None,self.shift,angle,not self.old.lost)
        # No edge-only prediction after the multiview observation window
        # expires. Require that the same fresh release view was evaluated.
        if self.corroborate and classic:
            classic=bool(self.fresh and self.belief is not None and np.isfinite(self.belief).all())
        late=bool(self.watch and self.renewal and elapsed>476)
        if late:
            # Outside the original window, a visual consensus alone can accept
            # an empty tray. Require fresh, centered physical evidence too.
            classic=bool(classic and last.get('centered') and not last.get('fallback',False)
                         and getattr(self,'stable_frame',False) and elapsed<=956)
            learned=False
        self.audit.append(dict(elapsed=elapsed,ordinary=bool(old),classic=classic,learned=learned,
                         scores=self.belief,displacement=self.shift,fresh=self.fresh))
        if self.watch:
            recent=self.audit[-4:]
            if self.recheck is None and deteriorating(recent):
                self.recheck=np.asarray(recent[0]['scores'])
                if self.rebound is not None:self.rebound.reset()
            if self.recheck is not None:
                if self.renewal:
                    self.audit[-1]['recovered_view']=renewed(self.audit[-1],last,angle)
                    if late and getattr(self,'check_late',False):
                        self.audit[-1]['close_view']=close_view(last,self.audit[-1],angle,self.stable_frame)
                    if six_views(self.audit) or (late and twelve_views(self.audit)):
                        # Clear the stale comparison only. Start the existing
                        # four-frame confirmation after the last supporting view.
                        self.recheck=None
                        self.extended=True
                        self.audit[-1]['renewed']=True
                        return False
                # Request new evidence after a simultaneous decline.
                # A fresh rebound in both views or the existing learned
                # consensus can restore eligibility. Never lower the gates.
                if learned or (classic and self.fresh and self.belief is not None and
                        np.all(np.asarray(self.belief)[:2]>=self.recheck[:2]-.025)):
                    self.recheck=None
                    if self.renewal:self.extended=True
                else:
                    self.audit[-1]['deteriorating']=True
                    if (self.renewal and self.rebound is not None
                            and self.rebound.vote(last,self.audit[-1],angle,self.stable_frame)):
                        # Only the current vote. Do not clear the veto for
                        # future images or waive the external stability check.
                        self.audit[-1]['rebound_vote']=True
                        return True
                    return False
        return classic or learned

def install(policy,corroborate=False):
    f=policy.finish
    assert f.allow_tick is None and f.close_tick is None and hasattr(f,'_hybrid_track')
    check=f.seat=MultiSeat(f.seat,corroborate)
    pack,post=policy.pack,f.post
    def at_release(obs,raw,arm):
        out=pack(obs,raw,arm)
        if policy.release_tick is not None:check.observe(obs)
        return out
    def verify(obs,raw,prev,t,released):
        if f.allow_tick is None:check.observe(obs)
        return post(obs,raw,prev,t,released)
    policy.pack=at_release
    f.post=verify
    return check

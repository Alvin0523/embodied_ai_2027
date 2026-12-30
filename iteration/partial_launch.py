"""Use the spare slots for the already planned batch while the original supervisor waits for all eight."""
from finish_progress import *
from shared_slots import trusted_slots
def specs_for(n):
    assert 18<=n<=25
    if n<=21:
        starts={18:[4621,4679,4723,4813],19:[4871,4933,5003,5011],20:[5077,5119,5167,5209],21:[5273,5323,5381,5441]}
        return [dict(r,scene_seed=starts[n][k%4]) for k,r in enumerate(read(S/'guardedC17.json'))]
    from aim_campaign import summarize
    recent=[r for s in range(17,22) for r in done(f'guardedC{s:02d}').values()]
    modes=list(dict.fromkeys(r['aim'] for r in recent))
    assert len(modes)==2
    table=summarize(recent,modes)
    winner=max(modes,key=lambda v:table[v])
    starts={22:[3329,2963,2539,2447],23:[3989,4093,4517,4561],24:[5461,5501,5563,5623],25:[5693,5717,5783,5849]}
    template=read(S/'guardedC21.json')[0]
    return [dict(template,aim=winner,scene_seed=s,extra_lid=b) for b in (False,True) for s in starts[n]]
def run():
    lock=open(F/'shared-slots.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for n in range(18,26):
        stage=f'guardedC{n:02d}'
        prev=f'guardedC{n-1:02d}'
        while pending():
            if len(done(stage))==8:break
            prior=done(prev)
            if any(v['premature'] or v.get('premature_sponge') for v in [*prior.values(),*done(stage).values()]):return
            if len(prior)<8 or (n>=22 and not (R/'FINISHED-C21').exists()):time.sleep(10);continue
            if (R/'FINISHED').exists():time.sleep(8);continue
            # Only help an active supervisor. Its own dispatch loop handles full capacity.
            with open(R/'follow.lock','a') as fd:
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:time.sleep(.1);return
            if ids(stage) and (active(queue(),stage) or len(ids(stage))>=2):time.sleep(12);continue
            slots=trusted_slots()
            if 0<slots<8 and pending():
                for r in prior.values():audit(r)
                specs=specs_for(n)
                if not ids(stage):spec(stage,specs)
                assert read(S/(stage+'.json'))==specs
                current=trusted_slots()
                if not 0<current<8:time.sleep(6);continue
                retry=bool(ids(stage))
                if retry and (capacity()>0 or active(queue(),stage)):time.sleep(6);continue
                missing=sorted(set(range(8))-set(done(stage)))
                if missing and pending() and submit(stage,missing,min(slots,current),retry=retry):
                    status(f'Testing packing from reset in {stage} with up to {min(slots,current)} concurrent GPUs')
            time.sleep(10)
        if not pending():return
if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc();alert('partial-launch','Review out/finish/logs/shared-slots.log')

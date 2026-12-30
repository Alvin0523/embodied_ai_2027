"""Post-run interpretation only. No automatic checkpoint promotion or job submission."""
from wipe_next import *
R=Path('out/recheck')
def write():
    info=read(O/'GalBot-recheck.json')
    assert len(info['live'])==8 and info['finished']==16
    follow=read(O/'GalBot-next.json');assert len(follow['assisted'])==4
    c=done(st(50));w5=collect('w5');w6=collect('w6')
    def verdict(group):
        got=sum(bool(r['credited']) for r in group)
        valid=sum(bool(r['valid']) for r in group)
        holds=sum(bool(r['valid']) and r['lost'] is None for r in group)
        return f'{len(group)} complete, {valid} valid starts, {holds} retained, {got} with contact'
    msg=['# GalBot · controller decisions','',stamp()+' · [Six-stage architecture](GalBot-final-plan.md) · [Measurements](GalBot-recheck.md) · [Follow-up trials](GalBot-next.md) · [Log](../log.md)','',
         '| Choice | Matched result | Decision |','|---|---|---|',
         '| [Hand prediction](GalBot-C49-hand-3459.mp4) | 1/4 stable openings vs 0/4, zero pickups | Keep as a challenger |',
         '| [INTACT-style pickup](GalBot-pickup-recheck.mp4) | 1/2 retained vs 1/2 direct after replay. 0/4 autonomous pairs gave both sides permission. | Paired training remains the incumbent. No proven advantage. |',
         '| Relative wrist targets with history | Full policy improved offline left wrist error by 7.25 and 6.65 mm | Check the two rounds below before replacing the opener |',
         '| Sampling and smoothing | Loss-biased sampling and action overlap both raised error twice | Leave disabled |',
         '| Closure appearance | Both fits still called 17/17 images closed just after the lid lifted. The motion veto passed only 18/44 endings. | Require independent geometry and a stability check |',
         '| Automatic corrective labels · W5 | '+verdict(w5)+' | Retain only with physical evidence |',
         '| Added clearance · W6 | '+verdict(w6)+' | Assisted repeat on one grip, limited evidence |','',
         '## C50 · identical history, different wrist targets','',
         '| Round | Complete pairs | Absolute stable / carry / packed | Relative stable / carry / packed | Premature permissions |','|---|---:|---|---|---:|']
    for j in (0,4):
        ks=[k for k in range(j,j+4) if k in c and k+8 in c]
        a,b=(tally([c[k+i] for k in ks]) for i in [0,8])
        def show(v):return ' / '.join(str(v[i]) for i in [1,4,7])
        msg.append(f'| {1+j//4} | {len(ks)}/4 | {show(a)} | {show(b)} | {a[8]+b[8]} |')
    msg+=['','Autonomous placement requires a stable box event after release, a valid sequence and no detected grip loss. The reduced wrist error is an offline training result. Assisted tests never contribute to the from-reset success count.','']
    if len(w5)==6 and len(w6)==4:note('summary-w5w6','W5 '+verdict(w5)+'. W6 '+verdict(w6)+'. See [comparison]('+str(O/'GalBot-next.md')+').')
    atomic(O/'GalBot-decisions.md','\n'.join(msg))
    return len(c)==16 and len(w6)==4 and len(w5)==6
if __name__=='__main__':
    lock=open(R/'decisions.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:
            if write():break
        except Exception:traceback.print_exc()
        if '--loop' not in sys.argv:break
        time.sleep(32)

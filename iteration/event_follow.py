"""Evaluate learned approaches to the final descent on matched resets."""
from carry_recover import *
def advance():
    for n,starts in [(9,[2963,2447,2539,3329]),(10,[2963,2447,2539,3329])]:
        stage=f'guardedC{n:02}'
        specs=[dict(v,carry_pair=pair,min_mean=.76,event_study=True) for pair in ((0,2) if n==9 else (2,0)) for v in rows([('fusion2',i) for i in starts],1680)]
        while not stopped() and not (R/'STOP').exists():
            results=done(stage)
            if any(v['premature'] for v in results.values()):
                status('Paused for early pickup in '+stage)
                alert(stage+'-lock','Inspect early pickup in '+stage)
                return
            if len(results)==len(specs):
                for v in results.values():audit(v)
                break
            if not ids(stage):
                if capacity()==8 and launch(stage,specs):status('Checking extra descent weighting in '+stage)
            elif not active(queue(),stage):
                if len(ids(stage))>=2:raise RuntimeError('Incomplete '+stage)
                submit(stage,sorted(set(range(len(specs)))-set(results)),capacity(),retry=True)
            time.sleep(5)
        else:return
    status('Descent weighting comparison complete. Review video and placement events.')
    atomic(R/'FINISHED',stamp())
if __name__=='__main__':
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert all(len(done(s))==8 and all(not v['premature'] for v in done(s).values()) for s in ('guardedC07','guardedC08'))
    if (R/'FINISHED').exists() and not (R/'FINISHED-C08').exists():(R/'FINISHED').rename(R/'FINISHED-C08')
    try:advance()
    except Exception:
        traceback.print_exc()
        status('Check descent comparison log.')
        alert('event-follow','Inspect out/carry/logs/event-follow.log')

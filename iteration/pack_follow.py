"""Evaluate learned approaches to the final descent on matched resets."""
from carry_recover import *
def advance():
    for n,starts in [(7,[2963,2447]),(8,[2539,3329])]:
        stage=f'guardedC{n:02}'
        specs=[dict(v,carry_pair=pair,min_mean=.76) for pair in (0,2,1,3) for v in rows([('fusion2',i) for i in starts],1680)]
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
                if capacity()==8 and launch(stage,specs):status('Comparing descent and release in '+stage)
            elif not active(queue(),stage):
                if len(ids(stage))>=2:raise RuntimeError('Incomplete '+stage)
                submit(stage,sorted(set(range(len(specs)))-set(results)),capacity(),retry=True)
            time.sleep(5)
        else:return
    status('Descent comparison complete. Review video and placement events.')
    atomic(R/'FINISHED',stamp())
if __name__=='__main__':
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert all(len(done(s))==8 and all(not v['premature'] for v in done(s).values()) for s in ('guardedC05','guardedC06'))
    if (R/'FINISHED').exists() and not (R/'FINISHED-C06').exists():(R/'FINISHED').rename(R/'FINISHED-C06')
    try:advance()
    except Exception:
        traceback.print_exc()
        status('Check descent comparison log.')
        alert('pack-follow','Inspect out/carry/logs/pack-follow.log')

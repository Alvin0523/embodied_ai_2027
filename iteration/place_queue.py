from carry_recover import *
def dispatch(n,specs):
    stage=f'guardedC{n:02d}'
    while not stopped() and not (R/'STOP').exists():
        a=done(stage)
        if any(v['premature'] or v.get('premature_sponge') for v in a.values()):
            status('Paused after early pickup in '+stage);alert(stage+'-check','Review early pickup permission in '+stage)
            return False
        if len(a)==len(specs):
            for v in a.values():audit(v)
            return True
        if not ids(stage):
            if capacity()==8 and launch(stage,specs):status('Testing packing from reset in '+stage)
        elif not active(queue(),stage):
            if len(ids(stage))>=2:raise RuntimeError('Incomplete '+stage)
            submit(stage,sorted(set(range(len(specs)))-set(a)),capacity(),retry=True)
        time.sleep(5)
    return False
def run():
    for n,starts in [(11,[3329,3329,2963,2447]),(12,[2963,3329,2539,2963])]:
        specs=[dict(r,carry_pair=k,event_study=True,min_mean=.76,drop_guard=True) for k in ((0,2) if n==11 else (2,0)) for r in rows([('fusion2',i) for i in starts],1540)]
        if not dispatch(n,specs):return
    status('Release comparison complete. Inspect the videos.')
    atomic(R/'FINISHED',stamp())
if __name__=='__main__':
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert all(len(done(s))==8 and not any(v['premature'] for v in done(s).values()) for s in ('guardedC09','guardedC10'))
    if (R/'FINISHED').exists() and not (R/'FINISHED-C10').exists():(R/'FINISHED').rename(R/'FINISHED-C10')
    try:run()
    except Exception:
        traceback.print_exc();status('Inspect release queue log')
        alert('release-run','Review out/carry/logs/place.log')

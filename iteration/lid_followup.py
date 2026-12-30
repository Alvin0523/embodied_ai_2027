"""Paired comparison of extra stable lid views after the pickup study."""
from aim_campaign import *
def run():
    while pending() and not (R/'FINISHED').exists():
        if any(v['premature'] or v.get('premature_sponge') for s in range(14,22) for v in done(stage(s)).values()):return
        time.sleep(30)
    if not pending():return
    assert all(len(done(stage(s)))==8 for s in range(14,22))
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (R/'FINISHED-C21').exists():(R/'FINISHED').rename(R/'FINISHED-C21')
    # Restart the reporting loops if they already exited. Each has a nonblocking single-writer lock.
    for script in ('carry-report','tray-status'):
        subprocess.run(['zellij','-s','codex','run','--no-focus','--close-on-exit','--cwd',str(Path.cwd()),'--','bash',f'pilot/{script}.sh'],check=True)
    recent=[r for s in range(17,22) for r in done(stage(s)).values()]
    modes=list(dict.fromkeys(r['aim'] for r in recent))
    assert len(modes)==2
    table=summarize(recent,modes)
    winner=max(modes,key=lambda v:table[v])
    print(stamp(),'paired comparison',table,winner,flush=True)
    spec=read(S/'guardedC21.json')[0]
    # Compare the camera decision with and without the extra evidence on identical starts.
    for n,seeds in [(22,[3329,2963,2539,2447]),(23,[3989,4093,4517,4561]),(24,[5461,5501,5563,5623]),(25,[5693,5717,5783,5849])]:
        if not pending():return
        specs=[dict(spec,aim=winner,scene_seed=s,extra_lid=extra) for extra in (False,True) for s in seeds]
        if not dispatch(n,specs):return
        a=[r for t in range(22,n+1) for r in done(stage(t)).values()]
        result={}
        for b in (False,True):
            z=[r for r in a if r['extra_lid']==b]
            result['expanded' if b else 'original']=dict(attempts=len(z),stable=sum(map(stable,z)),permit=sum(r['permit'] is not None for r in z),early=sum(r['premature'] for r in z),carry=sum(r['carry_tick'] is not None for r in z),placed=sum(placed(r) for r in z))
        atomic(O/'GalBot-lid-comparison.json',json.dumps(result,indent=2))
    status('Paired studies finished. Review the next failure before allocating more trials.')
    atomic(R/'FINISHED',stamp())
    alert('placement-review','Packing study finished. Review GalBot-tray.html and GalBot-lid-comparison.json.')
if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc()
        alert('more-views','Inspect out/finish/logs/lid-next.log')

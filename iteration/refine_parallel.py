"""Use part of the shared account for robustness. The remaining GPUs go to the next skill."""
from mv_frontier import *
def start_refinement():
    assert (D/'frontier.finished').exists()
    assert all(len(done(st(i)))==16 and safe(done(st(i)).values()) for i in range(38,42))
    base=read(S/'guardedC30.json')[0]
    fresh=unseen()[48:]
    assert len(set(fresh))==48
    known={r['scene_seed'] for i in range(29,43) for r in done(st(i)).values()}
    assert not known.intersection(fresh)
    for batch in range(43,49):
        stage=st(batch)
        seeds=fresh[(batch-43)*8:(batch-42)*8]
        plan=[dict(base,approach=m,scene_seed=v) for m in ('fusion2','blend2') for v in seeds]
        if not ids(stage):
            while pending() and free()<2:time.sleep(12)
            if not pending():return
            job=launch(stage,plan,max_workers=min(4,max(1,free()//2)))
            note('refine-'+stage,f'{stage} job {job}. Compare spatial and four-head mean on eight new starts with the same pickup predictor, carrier and camera checks. Keep sponge disabled during interlock review. The comparison leaves GPU capacity for new skills. Starts {seeds}.')
        assert read(S/(stage+'.json'))==plan
        items=wait(stage)
        if items is None or not safe(items):
            alert('refine-'+stage,'Check incomplete results or early permission before continuing the comparison.');return
        for m in ('fusion2','blend2'):
            q=tally([v for v in items if v['approach']==m])
            note('refine-'+stage+'-'+m,f'{stage} {names[m]} on eight starts. Stable lids {q[1]}, carries {q[4]}, placements {q[7]}, early permissions {q[8]}.')
        if batch==45:
            a=[v for i in range(43,46) for v in done(st(i)).values()]
            b=[v for v in a if v['approach']=='blend2'];c=[v for v in a if v['approach']=='fusion2']
            if tally(b)[7]==0 and tally(b)[4]<tally(c)[4] and tally(b)[1]<tally(c)[1]:
                note('refine-no-gain','The combined model placed nothing on 24 starts and had fewer carries and stable lids. End the blend comparison early.');return
    note('refine-done','Finished 48 matched new starts per opening policy. Review held-out placement and lid counts before any promotion.')
if __name__=='__main__':
    lock=open(D/'refine-parallel.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:start_refinement();break
        except Exception:traceback.print_exc();time.sleep(45)

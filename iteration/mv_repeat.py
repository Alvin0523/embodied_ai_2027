"""Repeat a verified autonomous placement using the same frozen weights and thresholds."""
from mv_schedule import *
from confirm_watch import done,ids,spec,S,active,O
from carry_report import audit
from mv_report import note
stage='guardedC30'
def packed(r):
    t=r.get('release_tick')
    return t is not None and not r['premature'] and not r.get('grip_lost') and r['scores'].get('3_part_in_box_stable',-1)>=t/50
def run():
    lock=open(D/'repeat.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending() and active(queue(),'guardedC29'):time.sleep(6)
    if not pending():return
    prev=done('guardedC29')
    assert len(prev)==12 and not any(r['premature'] for r in prev.values())
    assert packed(prev[6]) and (O/'GalBot-autonomous-6361.mp4').exists()
    for r in prev.values():audit(r)
    tmpl=read(S/'guardedC29.json')[6]
    assert tmpl['aim']=='mv-paired' and not tmpl['enable_next'] and tmpl['scene_seed']==6361
    starts=[6361,6547,6619,6689,6763,6361,6841,6917]
    plan=[dict(tmpl,scene_seed=k) for k in starts]
    if not ids(stage):
        while pending():
            jobs=queue()
            other=[v for v in jobs if v[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit'))]
            if any(v['premature'] for v in done('guardedC22').values()):return
            if not other:dep=[]
            elif all(v[1]=='ct-check-guardedC22' for v in other):
                if len(active(jobs,'guardedC22'))<1:continue
                if len([j for j in other if j[2]=='RUNNING'])<4 and len(other)>=4:time.sleep(4);continue
                dep=['--dependency=afterok:'+ids('guardedC22')[0],'--kill-on-invalid-dep=yes']
            else:time.sleep(8);continue
            slots=min(4,available([v for v in jobs if v not in other]))
            if slots>0:break
            time.sleep(6)
        else:return
        assert pending() and not ids(stage)
        spec(stage,plan);assert read(S/(stage+'.json'))==plan
        (S/stage).mkdir(exist_ok=True)
        job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=25','--gres=gpu:1',
              f'--array=0-3%{slots}',*dep,'-J','ct-check-'+stage,
              '-o',str(S/(stage+'-%A-%a.log')),'pilot/mv-repeat-pair.sh').split(';')[0]
        assert job.isdigit()
        atomic(S/(stage+'.id'),job)
        note('repeat-launched',f'After the verified C29 placement, submitted C30 job {job} with up to {slots} GalBot GPUs. Frozen weights and thresholds, two repeats of 6361 and six previously unused guarded scene seeds. Keep the two counts separate. This tests repeatability before adding sponge actions.')
        print(stamp(),'launched',job,dep,slots,flush=True)
    while pending() and active(queue(),stage):time.sleep(15)
    if not pending():return
    rows=done(stage);assert len(rows)==8
    for r in rows.values():audit(r)
    counts=[sum(packed(v) for v in rows.values() if (v['scene_seed']==6361)==repeat) for repeat in (True,False)]
    early=sum(v['premature'] for v in rows.values())
    note('repeat-end',f'C30 completed. Stable placements on {counts[0]}/2 repeats of 6361 and {counts[1]}/6 new starts. Early permissions in {early}/8. Review the hand contacts and placement before the next phase.')
    if early:alert('repeat-early','Review early permission in C30.')
    print(stamp(),counts,'early',early,flush=True)
if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc();alert('mv-repeat','Check multiview/logs/repeat.log');raise

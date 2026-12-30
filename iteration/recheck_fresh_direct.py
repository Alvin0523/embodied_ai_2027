"""From-reset test of the original seated-part check and sponge approach on two openers."""
from wipe_next import *
from sponge_audit import evidence
stage=st(54)
def protocol():
    original=read(S/(st(53)+'.json'))[0]
    assert original['enable_next'] and original['extra_lid'] and original['settled'] and original['drop_guard']
    assert original['aim']=='mv-direct' and original['sponge_method']=='aligned-central' and original['limit']==2900
    dest=S/(stage+'.json')
    if dest.exists():
        starts=[r['scene_seed'] for r in read(dest)[:8]]
    else:
        used=set()
        for f in S.glob('*.json'):
            data=read(f)
            if isinstance(data,list):used.update(r.get('scene_seed') for r in data if isinstance(r,dict))
        starts=random.Random(54162).sample([s for s in range(1010,5900) if s not in used],8)
    assert len(set(starts))==8 and max(starts)<7600
    return [dict(original,approach=name,scene_seed=u) for name in ('fusion2','motion0') for u in starts]
def report(plan,job):
    rows=done(stage)
    out=['# From reset through the sponge attempt','',stamp()+' · Job '+job+' · [Plan](GalBot-final-plan.md) · [Reports](GalBot-hourly.md)','',
         'Two groups of four starts. All eight positions are new to the logged comparison manifests. Both controllers use direct three-camera pickup and the original sponge alignment. The robot must confirm stable seating before approaching the sponge. There is no recorded prefix. Each preview ends at 58 seconds. A hold needs six elevated readings under load after the sponge point.','',
         '| Round | Start | Set | Opener | Stable lid | Placed | Sponge allowed | Closed | Grip evidence | Early |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for k in range(8):
        for j in (k,k+8):
            m=plan[j];a=rows.get(j)
            values=[1+k//4,m['scene_seed'],'Fresh',names[m['approach']]]
            if a:
                assert a['scene_seed']==m['scene_seed'] and not a.get('assisted') and a['enable_next']
                folder=next((S/stage).glob(str(j)+'-*/summary.json')).parent
                outcome=evidence(a,folder)
                early=bool(a['premature'] or a['premature_sponge'])
                if a['sponge_permit'] is None:outcome='No opportunity'
                values += ['1b_lid_stable_open' in a['scores'],placed(a),a['sponge_permit'] is not None,a['sponge_close'] is not None,outcome,early]
                if outcome=='hold candidate' or early:alert('c54-check-'+str(j),'Check C54 trial '+str(j)+' from reset. Grip '+outcome+', early '+str(early)+'. Review before changing controllers.')
            else:values+=['Pending']+['—']*5
            out.append('| '+' | '.join(map(str,values))+' |')
    atomic(O/'GalBot-fresh-direct.md','\n'.join(out)+'\n')
    return rows
def run():
    plan=protocol()
    print(stamp(),[r['scene_seed'] for r in plan[:8]],flush=True)
    if '--check' in sys.argv:return
    spec(stage,plan)
    assert read(S/(stage+'.json'))==plan
    note('c54-scheduled','One independent next step after job 89845. Compare direct pickup under both opening models with original approval checks, two groups of four fresh starts. Only start after all assisted handoffs are recorded without an early action. No automatic promotion. [Tracker]('+str(O/'GalBot-fresh-direct.md')+').')
    if not ids(stage):
        report(plan,'waiting for the matched handoff checks to finish')
        while alive():
            if not any(j[1]=='ct-shared-start' for j in queue()):
                tests=[read(p) for p in Path('out/recheck/shared_start').glob('??-*/summary.json')]
                if len(tests)!=10 or any(v['early'] for v in tests):
                    alert('c54-wait','Review the assisted handoffs before launching the fresh direct comparison.');return
                if lanes(queue())>=1:break
            time.sleep(8)
        if not alive():return
        assert len(done(st(53)))==16 and safe(done(st(53)).values()) and placed(done(st(53))[4])
        job=launch(stage,plan,max_workers=4)
        note('c54-start',f'C54 job {job} reconnects the original sponge approach after live seating verification. Compare spatial and absolute-history openers with direct pickup in two groups of four fresh positions. No recorded actions. Preserve the same 58 second limit and guards as C42. Exclude this practice set from the C43 to C48 comparison. [Tracker]('+str(O/'GalBot-fresh-direct.md')+')')
    assert read(S/(stage+'.json'))==plan
    job=ids(stage)[0]
    while pending():
        rows=report(plan,job)
        if len(rows)==16:
            for name in ('fusion2','motion0'):
                for fresh in (1,2):
                    v=[r for i,r in rows.items() if (i%8)//4+1==fresh and r['approach']==name]
                    note(f'c54-{name}-{fresh}',f'C54 {name}, group {fresh}. Four starts, stable lids {tally(v)[1]}, packed {tally(v)[7]}, sponge permissions {sum(r["sponge_permit"] is not None for r in v)}, closes {sum(r["sponge_close"] is not None for r in v)}, early {not safe(v)}. See [grip tests]('+str(O/'GalBot-fresh-direct.md')+').')
            return
        if not active(queue(),stage):
            time.sleep(10)
            if len(done(stage))<16:
                alert('c54-incomplete','Review incomplete C54 records and logs.');return
        time.sleep(20)
if __name__=='__main__':
    if '--check' not in sys.argv:
        lock=open(D/'fresh-direct.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()

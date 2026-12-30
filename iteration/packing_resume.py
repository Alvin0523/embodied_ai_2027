"""After review of C65, run guarded paired tests without promoting a false transition."""
from packing_loop import *
from packing_continuity import check
from sponge_audit import evidence
from collections import Counter
import os
REFERENCE=[(65,4),(60,5),(62,1),(65,6)]
def prior(n,i):
    return read(S/f'guardedC{n}.json')[i]
def plan(n,rows,observe):
    tag=f'guardedC{n}'
    disk=S/(tag+'.json')
    if disk.exists():return read(disk)
    def config(ref,method):
        return dict(ref,limit=3800,track_rule='observe' if observe else 'continuous',sponge_followup=method,pack_mode='original')
    if n==66:
        return [config(prior(i,k),m) for i,k in REFERENCE for m in ('standard','confirm')]
    if n==67 and not observe:
        return [config(prior(i,k),m) for i,k in [(60,5),(62,1),(57,0),(64,0)] for m in ('confirm','servo')]
    # Never specialize to a scene ID. Fit selection only uses earlier aggregate results.
    def rank(method):
        a=[r for r in rows if r['sponge_followup']==method and ok(r) and credited(r)]
        return (sum('4a_sponge_picked_up' in v['scores'] and v['sponge_close'] is not None for v in a),sum(v['sponge_close'] is not None for v in a))
    method=max(('confirm','standard','servo'),key=rank)
    if observe:method='standard'
    base=plan_live(n,'original',[])
    return [config(v,method) for v in base]
def report_live(jobs):
    packs=[j for j in jobs if j[1].startswith('pack-')]
    active=sum(j[-1] for j in packs if j[2]=='RUNNING')
    wait=sum(j[2]=='PENDING' for j in packs)
    records=[v for i in range(57,66) for v in autonomous('C'+str(i))]
    lines=['# Placement and sponge follow-up','',stamp()+f' · {active} GPUs working · {wait} pending tasks · [Release and approach](GalBot-release-C60-5.mp4) · [Latest confirmed placement](GalBot-release-C65-6.mp4) · [Decisions](../log.md)','',
        'C57–65 had 72 trials on 36 starting positions. There were 37 stable openings, 18 part lifts, 10 releases and 5 simulator packing points. Four points came after release. The other point preceded release on scene 3135 and is excluded from the verified count. Two correct sponge permissions and one false permission led to zero gripper closes. A permission is not a grasp.',
        '', '## Release measurements from fixed command replay','',
        'The last second of each replay supplies the minimum center clearance below the tray rim. A negative number means the center was above the rim. The solver and score are never inputs to the policy.','',
        '| Run | Scene | Post-release point | Margin below rim (mm) | Peak speed (mm/s) | Original permission |','|---|---|---|---|---|---|']
    if (ROOT/'REVIEW').exists():lines[2:2]=['**Architecture review** · Scheduled trials can finish. Further C-series launches are paused.','']
    for v in diagnostics('A18'):
        lines.append('| '+' | '.join(map(str,[v['key'],v['seed'],v['placement'],v['z_mm'],v['v_max_mm'],v['permission'] is not None]))+' |')
    lines+=['','## New full runs from reset','',
        'C66 and C67 use previously seen positions to diagnose the transition. Subsequent groups use fresh positions. All use the original release and a 76-second time limit. The revised check blocks action after a gap longer than one second in tray tracking. Observe mode disables sponge permissions and preserves the rest of the experiment if an unsafe approval recurs.',
        '','| Group | Completed | Packed | Correct permissions | False permissions | Gripper closed | Sponge point | Sustained grip candidates |','|---|---|---|---|---|---|---|---|']
    for n in range(66,89):
        label='C'+str(n)
        if not receipt(label):continue
        a=autonomous(label)
        counts=[label,len(a),sum(credited(v) for v in a),sum(credited(v) and not v.get('premature_sponge') and v.get('sponge_permit') is not None for v in a),sum(bool(v.get('premature_sponge')) for v in a),sum(v['sponge_close'] is not None for v in a),sum('4a_sponge_picked_up' in v['scores'] for v in a)]
        h=0
        for path in (S/('guarded'+label)).glob('*/summary.json'):
            v=read(path)
            if '4a_sponge_picked_up' in v['scores']:
                from sponge_audit import annotate,candidate
                h+=int(candidate(annotate(v,path.parent)))
        lines.append('| '+' | '.join(map(str,counts+[h]))+' |')
    lines+=['','[All autonomous trials and assisted tests](GalBot-packing-loop.md) · [Sponge evaluation](GalBot-hourly.md)']
    atomic(O/'GalBot-sponge-followup.md','\n'.join(lines)+'\n')
def step():
    jobs=queue();report_live(jobs)
    if not alive():return
    past=[];observe=False;failed=0
    for n in range(66,89):
        label='C'+str(n)
        stat=state(label,jobs)
        a=autonomous(label)
        if any(v.get('premature_sponge') for v in a):
            observe=True
            log_once(label+'-quarantine','A false sponge permission in '+label+' disqualifies this variant. Next groups log observations only after release. No approval from the suspect rule.')
        if any(v.get('premature') or v.get('early_closed') for v in a):
            alert(label+'-pickup-risk','Review pre-lid pickup in '+label+' before new from-reset runs.');return
        if stat=='active':return
        if stat in ('done','incomplete'):
            if stat=='incomplete':
                failed+=1
                alert('incomplete-'+label,'Partial results in '+label+'. Do not promote. Inspect worker logs.')
                if failed>=2:return
            else:
                past+=a
                log_once(label+'-summary',f"{label} from reset. {sum(credited(v) for v in a)}/{len(a)} packed. {sum(v['sponge_permit'] is not None for v in a)} permissions, {sum(bool(v['premature_sponge']) for v in a)} early or unsupported, {sum(v['sponge_close'] is not None for v in a)} sponge closures. [Monitor]({O}/GalBot-sponge-followup.md)")
            continue
        if a:raise RuntimeError('Found untracked results in '+label)
        if (ROOT/'REVIEW').exists():return
        slots=capacity(jobs)
        if slots<1:return
        if slots<3 and any(j[1].startswith('pack-') for j in jobs):return
        items=plan(n,past,observe)
        assert all(v['enable_next'] and v['settled'] and v['drop_guard'] and v['extra_lid'] and v['sponge_validated'] and v['aim']=='mv-direct' for v in items)
        assert len(items)==8 and all(items[j]['scene_seed']==items[j+1]['scene_seed'] for j in range(0,8,2))
        if observe:assert all(v['track_rule']=='observe' for v in items)
        path=S/('guarded'+label+'.json')
        if not path.exists():atomic(path,json.dumps(items,indent=2))
        (S/('guarded'+label)).mkdir(exist_ok=True)
        submit(label,items,'pilot/packing-live.sh',limit=8)
        return
def preflight():
    check()
    c=[r for r in autonomous('C65') if not ok(r)]
    assert len(c)==1 and c[0]['premature_sponge'] and c[0]['sponge_close'] is None and not c[0]['premature'] and c[0]['scene_seed']==6002
    assert read(ROOT/'A17/decision.json')['mode']=='original'
    for n in (66,67,68):
        configs=plan(n,[],False)
        assert all(v['limit']==3800 and v['track_rule']=='continuous' and v['pack_mode']=='original' for v in configs)
    print('Preflight passed',stamp(),flush=True)
if __name__=='__main__':
    lock=open(ROOT/'resume.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    preflight()
    if '--check' in sys.argv:sys.exit()
    log_once('C65-reviewed','C65-4 granted a false sponge approach at 45.92 seconds after a 1.68 second gap in tray tracking. No sponge closure. C60-5 and C62-1 had legitimate permissions and uninterrupted tracks. Replayed all three timelines with a one-second dropout veto. Both legitimate permissions survived and the false one was blocked. This is a retrospective screen, not independent validation. C66 retests these inputs and a placement with no permission from reset. Compare the existing sponge handoff with one extra frame only if the wrist is still seeing the target, one full candidate was recorded and all contact conditions pass again. The 9 mm correction rescued 1/8 on A17 and is not promoted. Separate A18 diagnostics replay all ten recent releases. New false permissions switch follow-ups to observation only. [Monitor]('+str(O/'GalBot-sponge-followup.md')+').')
    while alive():
        try:step()
        except Exception:traceback.print_exc()
        time.sleep(18)
    report_live(queue())

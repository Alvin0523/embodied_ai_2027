"""One bounded transfer comparison after A6 and C21. No scoring signals enter rollout control."""
import sponge_audit
from aim_campaign import *
from shared_slots import available
from collections import defaultdict
def accepted(r):
    rise=r['scores'].get('4a_sponge_picked_up')
    seat=r['scores'].get('3_part_in_box_stable')
    return (sponge_audit.candidate(r) and r['plausible_start'] and not r['early'] and placed(r) and rise is not None and
        r['permit'] is not None and r['next_grip'] is not None and
        seat<=r['permit']/50<=r['next_grip']/50<=rise)
def select(a):
    if len(a)!=8 or any(v['early'] or not v['plausible_start'] for v in a):return None
    group=defaultdict(list)
    for v in a:group[v['sponge_method']].append(v)
    eligible=[k for k,rows in group.items() if len(rows)==2 and all(accepted(v) for v in rows)]
    return min(eligible) if eligible else None
def prepare():
    target='guardedC28'
    hold=open(F/'transfer-watch.lock','a');fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if ids(target):return
    print(stamp(),'Awaiting completed C27 and A6. C21 remains the baseline comparison.',flush=True)
    while pending():
        a=[sponge_audit.annotate(read(f),f.parent) for f in (F/'assisted').glob('a6-*/summary.json')]
        b=list(done('guardedC27').values())
        if any(v['early'] for v in a) or any(v['premature'] or v.get('premature_sponge') for v in b):
            alert('transfer-early','New early permission in C27 or A6. Hold C28 for review.');return
        if len(a)==len(b)==8:break
        time.sleep(12)
    else:return
    for r in b:audit(r)
    winner=select(a)
    totals={}
    for corrected in (False,True):
        samples=[r for r in b if r['pickup_correction']==corrected]
        totals[corrected]=(sum(placed(r) for r in samples),sum(r['release_tick'] is not None for r in samples),sum(r['carry_tick'] is not None and not r['grip_lost'] for r in samples))
    use=totals[True]>totals[False]
    description=dict(when=stamp(),sponge=winner,sponge_hold_candidates=sum(accepted(r) for r in a),pickup_results=totals,pickup_correction=use)
    print(description,flush=True)
    atomic(O/'GalBot-transfer-decision.json',json.dumps(description,indent=2))
    # Keep the original pickup on ties. Compare two learned carry ensembles with
    # identical visual alignment on four starts, two previously unseen.
    template=read(S/'guardedC27.json')[0]
    settings=[dict(template,carry_pair=pair,scene_seed=seed,enable_next=winner is not None,
                   pickup_correction=use,sponge_method=winner,sponge_validated=winner is not None,
                   center_drive=True,limit=2260) for pair in (2,0) for seed in (3989,2963,6197,6269)]
    if winner is None:
        for row in settings:row.pop('sponge_method')
    while pending():
        launch=active(queue(),'guardedC21')
        if len(done('guardedC21'))==8 and not launch:
            alert('transfer-queue','C21 has already closed. Keep the scheduled opening comparisons.');return
        if launch:break
        time.sleep(8)
    else:return
    lock=open(F/'diag.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert pending() and not ids(target)
    jobs=queue();cur=active(jobs,'guardedC21')
    rest=[j for j in jobs if j not in cur]
    assert cur and len({j[0].split('_')[0] for j in cur})==1
    assert not any(j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for j in rest)
    cap=available(rest)
    assert cap>0
    activeid=cur[0][0].split('_')[0]
    assert activeid.isdigit()
    spec(target,settings);assert read(S/(target+'.json'))==settings
    (S/target).mkdir(exist_ok=True)
    job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=82G','--time=25','--gres=gpu:1',f'--array=0-7%{cap}','-J','ct-check-'+target,'--dependency=afterany:'+activeid,'-o',str(S/(target+'-%A-%a.log')),'pilot/approach-confirm.sh',target).split(';')[0]
    assert job.isdigit()
    atomic(S/(target+'.id'),job)
    print(stamp(),target,job,'after',activeid,'max concurrent',cap,flush=True)
    fcntl.flock(lock,fcntl.LOCK_UN)
    while pending() and active(queue(),target):time.sleep(18)
    rows=list(done(target).values())
    for v in rows:audit(v)
    if len(rows)!=8 or any(v['premature'] or v.get('premature_sponge') for v in rows):
        alert('transfer-review','Review C28 completeness and pickup permissions before using results.')
    print(stamp(),len(rows),'C28 completed',sum(placed(r) for r in rows),'packed',flush=True)
if __name__=='__main__':
    try:prepare()
    except Exception:
        traceback.print_exc()
        alert('transfer-watch','Inspect out/finish/logs/transfer-watch.log')

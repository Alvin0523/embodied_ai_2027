"""Bounded Zellij continuation. Assisted diagnostics and separate autonomous starts.
The policy receives no diagnostic measurements. Model changes are compared on fresh starts.
"""
from packing_slots import *
from confirm_watch import S,deadline
from packing_replay import recorded
from pathlib import Path
from collections import Counter
import random,sys,traceback,datetime
TRAIN=[x['key'] for x in FIRST]
CHECK=['C26-4','C31-2','C37-0','C39-5','C42-1','C42-4','C50-4','C51-7']
MODES=['settle','fine','center']
def diagnostics(label):
    return [read(p) for p in sorted((ROOT/label).glob('*/result.json'))]
def autonomous(label):
    return [read(p) for p in sorted((S/('guarded'+label)).glob('*/summary.json'))]
def receipt(label):
    f=ROOT/label/'job.id'
    return f.read_text().strip() if f.exists() else ''
def state(label,jobs):
    ident=receipt(label)
    if not ident:return 'new'
    if any(j[0].split('_')[0]==ident for j in jobs):return 'active'
    records=autonomous(label) if label.startswith('C') else diagnostics(label)
    if len(records)==len(read(ROOT/label/'plan.json')):return 'done'
    # Do not race the final worker's filesystem export.
    marker=ROOT/label/'departed'
    if not marker.exists():marker.touch()
    return 'incomplete' if time.time()-marker.stat().st_mtime>35 else 'active'
def log_once(label,msg):
    note('packing-loop-'+label,msg)
def group(label,plan,limit=3):
    if not plan:return
    if not receipt(label):submit(label,plan,limit=limit)
def verdict(label):
    rows=diagnostics(label);base={r['key']:r for r in rows if r['mode']=='audit'}
    scores={}
    for mode in MODES:
        treatment={r['key']:r for r in rows if r['mode']==mode}
        pairs=[(base[k],treatment[k]) for k in base.keys() & treatment.keys()
               if base[k]['placement']==base[k]['original'] and base[k]['ready'] and treatment[k]['ready']]
        gains=sum(not x['placement'] and y['placement'] for x,y in pairs)
        losses=sum(x['placement'] and not y['placement'] for x,y in pairs)
        scores[mode]=(gains,losses,len(pairs))
    return scores
def best(scores,minimum,required):
    valid=[m for m,(g,l,n) in scores.items() if n>=minimum and g>=required and l==0]
    return max(valid,key=lambda m:scores[m][0]) if valid else 'original'
def treatment():
    if (ROOT/'A17/decision.json').exists():return read(ROOT/'A17/decision.json')['mode']
    return 'original'
def inspect(jobs):
    """Separate evidence gathering. Retry missing A15 sources once."""
    a=state('A15',jobs)
    if a=='new':return group('A15',FIRST)
    if a=='active':return
    if a=='incomplete':
        missing=[r for r in FIRST if r['key'] not in {v['key'] for v in diagnostics('A15')}]
        b=state('A15R',jobs)
        if b=='new':return group('A15R',missing)
        if b=='active':return
        if b=='incomplete':
            alert('A15R-incomplete','A15 retry incomplete. Inspect packing-loop logs. Autonomous tests can continue.');return
    for label in ('A16','A17'):
        status=state(label,jobs)
        if status=='new':
            if label=='A16':
                # Repeat baseline in the same simulator series. Compare the pause with two bounded residuals.
                plan=[dict(key=k,mode=m) for k in TRAIN for m in ('audit','settle','fine','center')]
            else:
                decision=read(ROOT/'A16/decision.json')
                # Test the best supported candidate on other starts, or use a preselected small correction.
                mode=decision['mode'] if decision['mode']!='original' else 'fine'
                plan=[dict(key=k,mode=m) for k in CHECK for m in ('audit',mode)]
            return group(label,plan)
        if status=='active':return
        if status=='incomplete':
            alert('missing-'+label,f'{label} has incomplete pairs. No candidate can advance from these trials.');return
        f=ROOT/label/'decision.json'
        if not f.exists():
            scores=verdict(label);winner=best(scores,4 if label=='A16' else 7,1 if label=='A16' else 2)
            atomic(f,json.dumps(dict(mode=winner,results=scores)))
            log_once(label+'-decision',f'{label} matched assisted comparisons. For each candidate, rescues, regressions and valid paired starts were {scores}. Next comparison uses {winner}. A held-out candidate needs at least two rescues without a regression across seven or more pairs to enter an autonomous comparison. No deployment.')
def ok(v):
    return not v.get('premature') and not v.get('premature_sponge') and not v.get('early_closed')
def credited(v):
    return v.get('release_tick') is not None and v['scores'].get('3_part_in_box_stable',-1)>=v['release_tick']/50. and not v.get('grip_lost') and ok(v)
def plan_live(n,mode,old):
    stage=f'guardedC{n:02d}';path=S/(stage+'.json')
    if path.exists():return read(path)
    exclude=set()
    for f in S.glob('guardedC*.json'):
        items=read(f)
        if isinstance(items,list):exclude.update(x.get('scene_seed') for x in items if isinstance(x,dict))
    seeds=random.Random(10350+n).sample([i for i in range(1000,10000) if i not in exclude],4)
    ref=read(S/'guardedC54.json')[10]
    assert ref['aim']=='mv-direct' and ref['sponge_validated'] and ref['enable_next'] and ref['extra_lid']
    if mode=='original':pairs=[('fusion2','original'),('motion0','original')]
    else:
        # Choose the opener on prior fresh trials by placements, carry, then lid stability.
        def rank(a):
            rs=[v for v in old if v['approach']==a and v['pack_mode']=='original']
            return tuple(s/max(1,len(rs)) for s in (sum(credited(v) for v in rs),sum(v.get('carry_tick') is not None for v in rs),sum('1b_lid_stable_open' in v['scores'] for v in rs)))
        winner=max(['fusion2','motion0'],key=rank)
        pairs=[(winner,'original'),(winner,mode)]
    return [dict(ref,approach=a,scene_seed=seed,pack_mode=m) for seed in seeds for a,m in pairs]
def fresh(jobs):
    old=[]
    for n in range(57,89):
        label=f'C{n:02}';stage='guarded'+label;stat=state(label,jobs)
        data=autonomous(label)
        if any(not ok(r) for r in data):
            alert('packing-early-'+label,'Review early action in '+label+'. No more autonomous launches until it is reviewed.');return
        if stat=='active':return
        if stat=='incomplete':
            alert('packing-incomplete-'+label,'Incomplete '+label+' trials. Retain results without advancing any candidate.')
            if not data:return
            continue
        if stat=='done':
            old.extend(data)
            log_once(label+'-done',f'{label} finished. {sum(credited(v) for v in data)}/{len(data)} confirmed autonomous placements and {sum(v.get("sponge_permit") is not None for v in data)} sponge permissions. The guarded policy still controls all phase transitions.')
            continue
        if any(j[1]=='pack-A15' and 'JobHeldUser' in j[4] for j in jobs):return
        if capacity(jobs)<1:return
        if data:raise RuntimeError('Existing untracked results at '+stage)
        plan=plan_live(n,treatment(),old)
        assert all(plan[k]['scene_seed']==plan[k+1]['scene_seed'] for k in range(0,8,2))
        assert all(v.get('pack_mode') in ['original',*MODES] for v in plan)
        path=S/(stage+'.json')
        if not path.exists():atomic(path,json.dumps(plan,indent=2))
        (S/stage).mkdir(exist_ok=True)
        submit(label,plan,'pilot/packing-live.sh',limit=4)
        return
def report(jobs):
    activities=[j for j in jobs if j[1].startswith('pack-')]
    running=sum(j[-1] for j in activities if j[2]=='RUNNING')
    held=sum('JobHeldUser' in j[4] for j in activities)
    total=sum(j[-1] for j in jobs if j[2]=='RUNNING')
    stamp_now=stamp()
    status='Monitoring' if alive() else 'Submission window closed or stop flag present'
    rows=['# Placement tests and autonomous runs','',stamp_now+' · '+status+f' · {running} GalBot GPUs · {total} account GPUs · {held} GalBot tasks waiting for capacity','',
          '[Height replay](GalBot-rim-C55-7-audit.mp4) · [Two-angle videos](GalBot-side-clips.md) · [Wrist predictor](GalBot-motion-release.md) · [Log](../log.md)','',
          'Recorded commands reproduce each release. The simulator measurements are read afterwards. Positive clearance means the part center is below the rim. A negative value means the center is above it. The motion and clearance columns summarize the last second. The longest continuous qualifying interval must reach one second.','',
          '| Run | Scene | Method | XY margin mm | Rim clearance mm | Peak speed mm/s | Longest hold s | Credit |',
          '|---|---|---|---|---|---|---|---|']
    for label in ['A15','A15R','A16','A17']:
        for r in diagnostics(label):
            rows.append('| '+' | '.join(map(str,[label,r['seed'],r['mode'],r['xy_mm'],r['z_mm'],r['v_max_mm'],r['hold'],r['placement']]))+' |')
    rows+=['','Audit replays the original commands. Settle pauses for 0.48 s before opening. Fine and center use the same pause and correct up to 9 or 18 mm toward the last visually estimated tray center. These assisted results never count toward the autonomous score.','',
           '## From reset','', '| Group | Completed | Stable lid | Carry | Released | Packed | Sponge permission | Early |','|---|---|---|---|---|---|---|---|']
    for n in range(57,89):
        label=f'C{n}';a=autonomous(label)
        if receipt(label):
            rows.append('| '+' | '.join(map(str,[label,len(a),sum('1b_lid_stable_open' in v['scores'] for v in a),sum(v.get('carry_tick') is not None for v in a),sum(v.get('release_tick') is not None for v in a),sum(credited(v) for v in a),sum(v.get('sponge_permit') is not None for v in a),sum(not ok(v) for v in a)]))+' |')
    rows+=['','## Slurm','']
    for f in sorted(ROOT.glob('*/job.id')):
        job=f.read_text().strip();events=[j for j in activities if j[0].split('_')[0]==job]
        counts=Counter(('waiting for capacity' if 'JobHeldUser' in j[4] else j[2].lower()) for j in events)
        summary=', '.join(str(v)+' '+k for k,v in counts.items()) or 'left queue'
        rows.append('- '+f.parent.name+' · '+job+' · '+summary)
    atomic(O/'GalBot-packing-loop.md','\n'.join(rows)+'\n')
    atomic(O/'GalBot-packing-loop.json',json.dumps(dict(updated=stamp_now,unix=time.time(),running=running,total=total,held=held,queue=activities,status=status),indent=2))
def main():
    log_once('start','A15 uses recorded commands and a read-only observer in the local simulation process. No simulator state is available to the robot. Scene 1561 rested 5.48 mm above the rim at zero speed. A missing linked-directory path caused the first 6841 process to exit. Fixed the launch path and scheduled retry of missing sources. A16 separates a dwell from small visual centering corrections. A17 checks a candidate on eight separate releases. Fresh C57 onward uses direct pickup with original guards. Recheck available GPUs and stop/deadline flags before every submission. [Monitor]('+str(O/'GalBot-packing-loop.md')+').')
    while alive():
        try:
            jobs=queue();report(jobs)
            inspect(jobs)
            fresh(queue())
        except Exception:
            traceback.print_exc()
        time.sleep(20)
    report(queue())
if __name__=='__main__':
    lock=open(ROOT/'continue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    main()

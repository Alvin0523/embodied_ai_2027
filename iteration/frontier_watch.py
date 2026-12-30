"""Monitor development experiments and reuse freed budget only inside submitted arrays."""
import fcntl,time,json,traceback,datetime
from pathlib import Path
from confirm_watch import queue,deadline,shell,stamp,atomic,O,read
from phase_tracks import tick,status,job
from packing_slots import D,capacity,alive,note
from shared_slots import throttle
from frontier_clip import clip
R=Path('out/recheck')
G=R/'frontier-wipe'
F=R/'phase-full'
H=R/'frontier-chain'
A=R/'packing-loop'/'F19'
P={'chain':H,'wipe':G,'wall':R/'frontier-wall','pair':A,'lift':R/'frontier-lift'}
LIMIT={'chain':8,'wipe':4,'wall':2,'pair':20,'lift':4}
P.update({k:R/('frontier-'+k) for k in ['replace','close','faces','retry']})
LIMIT.update(replace=2,close=4,faces=2,retry=2)
def folder(k):
    return G if k in ('wall','lift','faces') else P[k]
def results(k):
    d=P[k];j=job(d)
    if not j:return []
    if k=='pair':return sorted(d.glob('*-*/result.json'))
    return sorted((folder(k)/j).glob('*/summary.json'))
def late_rows():
    lines=['','## Independent replacement and closure diagnostics','',
          'These starts skip unfinished work. Measurements are recorded separately after control. The standard scorer still requires the preceding stages.','',
          '| Stage | Job and index | Scene | Measured result |','|---|---|---|---|']
    for k in ('replace','retry','close'):
        j=job(P[k])
        for path in results(k):
            x=read(path)
            m=x['physics']
            detail=(f"Valid start {x.get('valid_prefix')}, measured hold {x.get('measured_hold')}, peak rise {m['new_lift_mm']} mm, continuous lift {m['longest_lift_s']} s, final distance {m['target_end_mm']} mm, settled after lift {m['settled_after_lift']}"
                   if k!='close' else f"Valid start {x.get('valid')}, physical return with hands clear {x.get('physical_return')}, timing {x.get('closure_timing')}, started open {m['open_at_cut']}, final stable closure {m['closed_final_s']} s, one-second return {m['returned_closed_one_second']}")
            try:
                from frontier_stage_video import make
                detail+=' · '+make('replace' if k=='retry' else k,path)
            except Exception:traceback.print_exc()
            tr=j+'-'+path.parent.name
            lines.append(f"| {k} | [{tr}]({path.resolve()}) | {x.get('scene','—')} | {detail} |")
            note('late-trial-'+tr,f"Assisted {k} {tr}. {detail}. Independent measurements only. [Result]({path.resolve()}).")
    return lines
def adjust():
    if not alive() or (R/'STOP').exists() or (G/'STOP').exists() or (A.parent/'STOP').exists():return
    with open(D/'match-submit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=queue();spare=capacity(jobs)
        if not spare:return
        # Keep released capacity available for the new correction trials.
        if any((R/(name+'.log')).is_file() and not job(R/name) for name in
               ['intent-recenter','intent-contact','intent-close','intent-tip']):return
        if P['retry'].is_dir() and not job(P['retry']):return
        if any(not job(P[k]) for k in ('chain','wall','pair','close','replace','lift','faces')):return
        for k,target in [('chain',2),('pair',2),('lift',2),('close',2),('chain',4),('pair',4)]:
            d=P[k];j=job(d)
            if not j.isdigit() or (d/'STOP').exists():continue
            tasks=[r for r in jobs if r[0].startswith(j+'_') and r[1]=='ecm-phase-'+k]
            if len(tasks)<2 or any(r[-1]!=1 for r in tasks):continue
            pending=[x for x in tasks if x[2]=='PENDING' and 'JobHeld' not in x[4]]
            if not pending:continue
            cap=throttle(j,pending[0][0])
            if not cap or cap>=min(len(tasks),target):continue
            new=min(len(tasks),target,cap+spare)
            check=queue()
            if {(x[0],x[2]) for x in jobs}!={(x[0],x[2]) for x in check} or capacity(check)<new-cap:return
            shell('scontrol','update','JobId='+j,'ArrayTaskThrottle='+str(new))
            note('scale-'+j+'-'+str(new),f'Freed account capacity. Increased job {j} concurrency from {cap} to {new} under the eight-GPU limit. Same trials and deadline.')
            return
def update():
    jobs=queue()
    rows=['# GalBot tests on Dec 28','',stamp()+' · [Run history](GalBot-phase-tracks.md) · [Decisions](../log.md)','',
          'Scores from separate starts cannot be combined. The highest prior autonomous preview was 4/13.','']
    f=job(F)
    if (F/f/'summary.json').is_file():
        r=read(F/f/'summary.json')
        rows+=[f"Full reset check {f} earned {r['score']}/13 in {r['steps']:,} steps. Verified end of episode = {r['valid']}. [First 40 s at 4x](GalBot-autonomous-92907.mp4) · [Result]({(F/f/'summary.json').resolve()})"]
    else:rows+=[f"Full reset {f} · {status(F,jobs)} · last marker {tick(F/'logs'/(f+'.log')):,}/45,000."]
    rows+=['','| Test | Job | GPU workers | Finished |','|---|---|---|---|']
    for k,label in [('chain','From reset, 4,800 steps'),('wipe','Assisted floor'),('wall','Assisted wall'),('lift','Assisted transport'),('pair','Assisted placement'),('faces','Assisted wall sequence'),('replace','Assisted replacement'),('retry','Assisted replacement with revised braking'),('close','Assisted lid return')]:
        if not P[k].exists():
            rows.append(f'| {label} | — | offline checks | 0/{LIMIT[k]} |')
            continue
        d=P[k];j=job(d)
        total=len(results(k));n=LIMIT[k]
        if (d/'plan.json').exists():n=len(read(d/'plan.json'))
        state=status(d,jobs) if j else 'waiting for capacity' if time.time()+27*60<deadline else 'window closed'
        if state=='left Slurm queue':state='inspect missing results' if total!=n else 'complete'
        rows.append(f"| {label} | {j or '—'} | {state} | {total}/{n} |")
    rows+=['','## From reset on chosen development starts','','Both variants use the motion-history opener, three-camera pickup and an observation-driven handoff to the floor policy. These previews are shorter than a full episode.','',
           '| Scene | Descent | Score | Verified pack | Sponge close | Live wipe started | Face credit | Stop |','|---|---|---|---|---|---|---|---|']
    for path in results('chain'):
        r=read(path)
        row=[r['scene'],'bounded' if r['bounded'] else 'reference',str(r['score'])+'/13',r['verified_pack'],r['sponge_close'],r['floor_start'],r['contact'],(r['stop'] or {}).get('reason','—')]
        rows.append('| '+' | '.join(map(str,row))+' |')
        note('live-chain-'+job(H)+'-'+path.parent.name,f"From reset development preview, job {job(H)}, trial {path.parent.name} · {row}. Unsupported permission = {r['unsupported']}. [Result]({path.resolve()}).")
    rows+=['','## Assisted starts','','Only the motion after handoff is under live control. A recorded pickup or floor contact earns no new credit. Grip checks use camera and gripper readings.','',
           '| Trial | Scene | Handoff valid | New wipe credit | Lost after | Grip retained | Live video |','|---|---|---|---|---|---|---|']
    for k in ('wipe','wall','lift','faces'):
        for path in results(k):
            r=read(path);dest=path.parent
            trial=dest.parent.name+'-'+dest.name
            link='—'
            if r['valid']:
                try:link='[Clip]('+clip(dest).name+')'
                except Exception:traceback.print_exc()
            lost='—' if r['lost'] is None else f"{(r['lost']-r['cut'])/50:.2f} s"
            row=[trial,r['scene'],r['valid'],', '.join(r['credited']) or '—',lost,r['retained_candidate'],link]
            rows.append('| '+' | '.join(map(str,row))+' |')
            note('assisted-new-'+trial,f"Assisted {k} {trial} on {r['scene']}. Live points {r['credited']}. Retained grip candidate = {r['retained_candidate']}. Lost after {lost}. [Result]({path.resolve()}).")
    rows+=['','The two 93112 runs repeated the same first wall contact before the commands differed during withdrawal. Count one wall on one start. [Recorded floor followed by live wall control](GalBot-floor-wall-93112-0.mp4).']
    rows+=late_rows()
    rows+=['','## Placement and later tasks','']
    if len(results('pair'))==20:
        if not (A/'evaluation.json').exists():
            from frontier_predict import evaluate
            evaluate()
        counts=read(A/'evaluation.json')['counts']
        data='Assisted stable after two seconds out of ten releases in eight scenes. '+', '.join(f"{k} {v['stable']}/10" for k,v in counts.items())+'.'
        rows+=[data,f"[Paired outcomes]({(A/'evaluation.json').resolve()})"]
        note('f19-outcomes',data+' No promotion from this test alone.')
    else:rows+=['The forecast chose a correction on 9/10 recorded releases before the alternative trials. Awaiting matched controls.']
    rows+=['',f"Replacement timing is blocked. The learned trigger opened early on 35/44 demonstration sequences. [Timing]({(R/'frontier-late/grip-head.json').resolve()})",
         '',f"The lid gap check rejected 45/46 opening windows and passed 44/44 demonstration endings. This offline detector alone cannot verify a closure. See the separate lid return diagnostics above. [Results]({(R/'frontier-late/closure.json').resolve()})"]
    atomic(O/'GalBot-frontier.md','\n'.join(rows)+'\n')
    print(stamp(),*[str(k)+'='+str(len(results(k))) for k in P],flush=True)
if __name__=='__main__':
    with (R/'frontier-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<deadline+600:
            for func in (update,adjust):
                try:func()
                except Exception:traceback.print_exc()
            time.sleep(35)

"""Take a single team snapshot, locally. Never starts or modifies a Slurm job."""
from pathlib import Path
import json, os, sys, time, datetime as dt, fcntl
from confirm_watch import atomic, read, queue, O, stamp
from phase_tracks import job, tick

R=Path('out/recheck')
E=R/'evening'
def live():
    jobs=queue()
    account=sum(q[-1] for q in jobs if q[2]=='RUNNING')
    data=[]
    issues=[]
    for d in [E/n for n in ('pickup','grasp','install','wipe','compare','generalize','repeat','extended','cross')]+sorted(R.glob('night-*')):
        jid=job(d)
        if not jid or not (d/'plan.json').exists():continue
        spec=read(d/'plan.json')
        n=len(spec)
        tasks=[j for j in jobs if j[0].split('_')[0]==jid]
        rows=[]
        missing=[]
        for i in range(n):
            p=d/jid/str(i)/'summary.json'
            if p.exists(): rows.append(read(p))
            elif not any(j[0] in (jid,f'{jid}_{i}') for j in tasks): missing.append(i)
        assisted=(rows and all(r.get('assisted') for r in rows)) or any(z.get('assisted') for z in spec)
        kind='assisted' if assisted or d.name in ('wipe','install','grasp') or d.name.startswith(('night-wipe','night-install','night-roll','night-close','night-handoff','night-shift','night-near','night-sweep')) else 'from reset'
        if (rows and all(r.get('study')=='fit' for r in rows)) or spec[0].get('kind')=='fit':kind='training'
        active=[t for t in tasks if t[2]=='RUNNING']
        pending=sum(t[2]=='PENDING' for t in tasks)
        for item in active:
            path=d/'logs'/(item[0].replace('_','-')+'.log')
            if path.exists() and time.time()-path.stat().st_mtime>420:
                issues.append(f'{item[0]} log older than seven minutes. Check the worker.')
        if missing: issues.append(f'{jid} missing indices {missing}.')
        def count(k):return sum(bool(r.get(k)) for r in rows)
        if kind=='from reset':
            metric=' · '.join(str(c) for c in (sum(r.get('stable') is not None for r in rows),count('verified_lift'),count('verified_pack'),count('verified_sponge')))
            if any(r.get('premature') or r.get('unsupported') for r in rows):
                issues.append(f'{jid} timing failure. Review before promotion.')
        elif kind=='training':
            metric='fit'
            if rows and 'variants' in rows[0] and 'paired' in rows[0]['variants']:
                v=rows[0]['variants']
                metric=f"paired wrist variation {v['paired']['held']['wrist_mm']:.2f} mm vs {v['demo']['held']['wrist_mm']:.2f} mm"
        elif 'handoff' in d.name:
            metric=f"{count('valid_prefix')} valid, {count('verified_pack')} packed, {sum(r.get('permit') is not None for r in rows)} permitted, {count('verified_sponge')} picked"
            if count('unsupported') or count('premature'):issues.append(f'{jid} assisted timing failure. Quarantine for review.')
        elif 'close' in d.name:
            metric=f"{count('valid_prefix')} valid, {sum(r.get('side_arrived') is not None for r in rows)} arrived, {count('physical_press_closed')} closed"
        elif 'install' in d.name: metric=str(sum(bool(r.get('physical_placement')) for r in rows))+' seated'
        elif d.name in ('night-wipe','night-roll','night-shift'):
            from night_wipe_clip import facts
            per=[]
            for f in (d/jid).glob('*/summary.json'):
                if read(f).get('valid') and (f.parent/'wrist-evidence.json').exists():
                    try: _,faces,_=facts(f.parent)
                    except (AssertionError,ValueError,KeyError,StopIteration,FileNotFoundError) as error:
                        issues.append(f'{jid}/{f.parent.name} face report {type(error).__name__}. Verify before counting.')
                        continue
                    per.append([k for k,z in faces.items() if z['credited_while_held']])
            metric=f"{sum('floor' in p for p in per)} held floor, {sum(any(k.startswith('wall') for k in p) for p in per)} held wall, {sum(len(p)>=2 for p in per)} multi-face"
        elif 'near' in d.name or 'sweep' in d.name:
            metric=f"{count('valid')} valid, {count('individual_held')} with held event"
        elif 'wipe' in d.name: metric=str(sum(bool(r.get('floor_with_retention')) for r in rows))+' retained floor, '+str(sum(bool(r.get('wall_with_retention')) for r in rows))+' wall'
        elif 'grasp' in d.name: metric=str(sum(bool(r.get('verified_lift')) for r in rows))+' lifted'
        else:metric='see report'
        data.append(dict(name=d.name,jid=jid,kind=kind,n=n,done=len(rows),active=len(active),pending=pending,metric=metric,folder=str(d.resolve())))
    return account,data,issues

def main():
    account,data,issues=live()
    now=stamp()
    fin=sum(v['done'] for v in data)
    queued=sum(v['pending'] for v in data)
    run=sum(v['active'] for v in data)
    lines=['# GalBot team report','',f'**{now}** · {run} project workers running · {queued} queued · {fin} results · {account} of 8 account GPUs in use','',
        '[Team plan](GalBot-team-plan.md) · [Decision log](../log.md) · [4/13 development clip](GalBot-evening-94294-3.mp4) · [Independent review]('+str((R/'night-review/review.md').resolve())+')','',
        'This is a timestamped snapshot. Check Slurm under the Progress tab for current allocation. Counts cover the evening and follow-up panels. The user-held decoder is excluded from queued experiments.','']
    if (R/'team-note.md').is_file():lines.extend([(R/'team-note.md').read_text().strip(),''])
    if issues: lines.extend(['## Items to check','',*['- '+i for i in issues],''])
    lines+=['## Results by job','',
        'The four counts for a start from reset are stable lid, verified lift, verified packing and verified sponge pickup. Each measures a physical event with its prerequisites. They are separate from the raw score. Rows with no results are pending. Assisted results cannot be added to full scores.','',
        '| Group | Job | Start | Running | Queued | Done | Milestones |','|---|---|---|---:|---:|---:|---|']
    for a in data:
        lines.append(f'| {a["name"]} | [{a["jid"]}]({a["folder"]}/{a["jid"]}) | {a["kind"]} | {a["active"]} | {a["pending"]} | {a["done"]}/{a["n"]} | {a["metric"] if a["done"] else "—"} |')
    lines.extend(['','For repeatability, group observations by scene. Different initial actions occurred before some interventions. The first two pickup trials lack later-stage fields and had no box event.',''])
    report='\n'.join(lines)
    atomic(O/'GalBot-team-status.md',report)
    history=O/'team-reports'
    history.mkdir(exist_ok=True)
    atomic(history/(time.strftime('%Y%m%d-%H%M',time.gmtime(time.time()+28800))+'.md'),report)
    atomic(O/'GalBot-team-status.json',json.dumps(dict(time=now,account=account,jobs=data,issues=issues),indent=2))
    print('\n'.join(lines[:3]+issues))
    src=Path('log.md')
    dst=O.parent/'log.md'
    with dst.open('ab') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        old=dst.read_bytes()
        current=src.read_bytes()
        if current.startswith(old):f.write(current[len(old):])
        elif not old.startswith(current):print('Diverging log copies. Review before merging.')
if __name__=='__main__': main()

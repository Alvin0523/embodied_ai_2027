"""Post-run matched comparisons for the small pilot arrays, with intervention counts."""
from pathlib import Path
import json,statistics
from datetime import datetime,timezone,timedelta
from confirm_watch import atomic
from feedback_paired import H,read,check,O

groups={'floor-repeat':'Floor retry and contact hold','wall-reserve':'Shoulder clearance','wall-combine':'Clearance and roll',
        'reserve-margin':'Adaptive roll and clearance','pad-pivot':'Pitch in free space','shift-balance':'First lateral correction',
        'release-both':'Release relief','look-both':'First reach prediction','travel-press':'Progress-checked shift',
        'slide-press':'Single retry after slip','slide-travel':'Slip and final-wall shift',
        'early-seat':'Limit loaded placement corrections','guarded-wall':'Pressure windows',
        'guarded-trial':'Combined recovery test','whole-feedback':'Participant with recovery',
        'wrist-review':'Extended placement and wrist checks','whole-next':'Combined participant'}
def equipment(data):
    f=data.get('sides')or[]
    later=data.get('later')or{}
    pipeline=later.get('install_log')or[]
    roll=data.get('settle_roll')or[]
    moves=dict(roll=any(x.get('roll') for x in roll),pitch=any(x.get('tilt') for x in roll),
        shift=any(x.get('lateral_adjustment') for x in f),room=any(x.get('correction') for x in f),
        load=any(x.get('wait_load') for x in f),exit=any(x.get('extra_lift') for x in f),
        wall_guard=any(x.get('early_relief') or x.get('load_transition') for x in f),
        unload=any(x.get('anti_windup') for x in pipeline),
        slide=any(x.get('slide')for x in data.get('press_retry')or[]),
        retry=any(x.get('action')=='rearm'for x in data.get('press_retry')or[]),
        floor=any(x.get('action') in ('observe','retry')for x in (data.get('floor_response')or[])),
        reach=any(data.get(n)for n in ('reach_forecast','transport_forecast')),
        release=any(x.get('relieve')or x.get('finger_reload')for x in pipeline),
        camera=any(x.get('renewed')for x in data.get('seat_multiview')or[]),
        support=any(x.get('two_views')for x in data.get('gate')or[]))
    return [k for k,v in moves.items() if v]
def publish():
    ref=read(O/'GalBot-integrated.json')
    assert str(ref['job'])=='101426'
    locked={p['start']:p['current']for p in ref['rows']}
    assert len(locked)==20 and sum(v['score']for v in locked.values())==170
    tab=[];db={};samples=[]
    focus={'floor-repeat':'floor','wall-reserve':'room','wall-combine':'room','reserve-margin':'room',
           'pad-pivot':'pitch','shift-balance':'shift','travel-press':'shift','release-both':'release',
           'slide-press':'retry','slide-travel':'retry','look-both':'reach','wrist-review':'camera','early-seat':'unload','guarded-wall':'wall_guard'}
    for name,title in groups.items():
        d=H/name
        if not (d/'job.id').is_file():continue
        job=(d/'job.id').read_text().strip()
        plan=read(d/'plan.json')
        rows=[]
        for i,c in enumerate(plan):
            if not (d/job/str(i)/'summary.json').is_file():continue
            a=check(d,i,job,c,c.get('interface')=='participant')
            assert not a['flags'],(name,i,a['flags'])
            calls=read(d/job/str(i)/'handoff.json')
            origin=locked.get(c['scene'])
            actions=equipment(calls)
            a.update(start=c['scene'],old=origin['score']if origin else None,changes=actions)
            rows.append(a)
            samples.append(f"| [{job}_{i}]({a['summary']}) | {title} | {c['scene']} | {a['old'] if origin else '—'} | {a['score']} | {''.join('✓' if f else '·' for f in a['faces'])} | {', '.join(actions) or '—'} |")
        common=[r for r in rows if r['old'] is not None]
        prior=sum(r['old']for r in common)
        nex=sum(r['score']for r in common)
        n=len(rows)
        metric=focus.get(name)
        count=sum(metric in r['changes']for r in rows)
        u=f"{metric} {count}/{n}" if metric and n else '—'
        wipes=sum(all(r['faces']) for r in rows)
        complete=sum(r['score']==13 for r in rows)
        ratio=f"{prior} → {nex} ({nex-prior:+})" if common else '—'
        tab.append(f"| {title} | {job} | {n}/{len(plan)} | {len(common)} | {ratio} | {str(wipes)+'/'+str(n) if n else '—'} | {str(complete)+'/'+str(n) if n else '—'} | {u} |")
        db[name]=dict(job=job,common=len(common),prior=prior,new=nex,rows=rows)
    now=datetime.now(timezone(timedelta(hours=8))).strftime('%d %b %H:%M SGT')
    report=['# GalBot pilot comparisons','',now,'',
        'Matched points compare each completed pilot to [participant 101426](GalBot-integrated.md) on their common starts only. Wipes and finishes count all finished trials, including unmatched ones. Different pilot groups use different starting poses. Some pilots run through a research harness. A trigger means the code acted at least once in an episode. It gives no causal estimate.',
        '','| Experiment | Job | Finished | Matched | Paired points | All wipes | Finished 13 | Trigger |','|---|---|---:|---:|---:|---:|---:|---|',*tab,
        '','The [coordinated participant](GalBot-coordinated.md) uses one frozen controller. Each pilot keeps its own result. Do not add their points together. Every completed score is checked against its raw event log.',
        '','## Evidence by trial','',
        'Surfaces are floor, +X, −Y, −X and +Y. Room means extra base travel, shift is a change to the lateral wall target, load waits for a steady jaw, exit allows extra lifting time and support uses a second camera to confirm a held sponge. Only the listed experimental changes are tracked. The earlier learned approach and physical guards also run.',
        '','| Trial | Approach | Start | Earlier | New | Surfaces | Recorded changes |','|---|---|---:|---:|---:|---|---|',*samples,'']
    atomic(O/'GalBot-pilots.md','\n'.join(report))
    atomic(O/'GalBot-pilots.json',json.dumps(db,indent=1))
    print(*tab,sep='\n')
if __name__=='__main__':publish()

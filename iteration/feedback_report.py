"""One-shot development report for concurrent tests. No jobs launched by this script."""
from generalist_report import O,save_file
from hybrid_launch import H,read,stamp,queue
from pathlib import Path
from collections import Counter
import json,datetime
D=H.parent/'dock'
def dashboard():
    tasks={j[0]:j for j in queue()}
    active=[v for v in tasks.values() if v[2]=='RUNNING']
    gpu=sum(j[-1] for j in active)
    msg=['# GalBot tests in parallel','',f"{stamp()} · {gpu}/10 GPUs allocated · DEVELOPMENT",
        '', 'A from-reset run starts without a prior action sequence. These hybrid trials use GR00T vision features, learned action heads and programmed feedback. All numbers below are partial simulator previews unless the run explicitly reached 45,000 steps or terminated successfully. The sealed evaluation starts are excluded.',
        '', '## From reset','', '| Change | Job | Finished | Running | Waiting | Missing | Excluded | Lid stable | Part lifted | Packed | Sponge | Any wipe | Best /13 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    info=[]; details=[]
    for p in sorted(H.glob('*/job.id'),key=lambda x:int(x.read_text().strip())):
        root=p.parent;name=root.name
        if not name.startswith(('gain-','rail-','seat-','fresh-','closed-','field-','mix-','point-','fuse-','live-','guide-','drive-','join-','lift-','relief-','finish-','panel20-','spatial-','client-','refine-')):continue
        job=p.read_text().strip();plans=read(root/'plan.json')
        results=[];count=Counter()
        for i,plan in enumerate(plans):
            folder=root/job/str(i)
            item=folder/'summary.json'
            if item.exists():
                r=read(item)
                assert r['scene']==plan['scene'] and not r['assisted']
                results.append(r)
                if (folder/'handoff.json').exists():
                    a=read(folder/'handoff.json')
                    q=a.get('grasp_evidence',[]);m=a.get('seat_multiview',[])
                    count['requests']+=int(any(z['request'] and not z['was_closed'] for z in q))
                    count['rejections']+=int(any(z['request'] and not z['approved'] and not z['was_closed'] for z in q))
                    count['recovered']+=int(any(v[-1] for v in a.get('lid_recovery',[])))
                    count['reached']+=int(any('adjustment' in z for z in q))
                    count['multi']+=int(any(z['learned'] for z in m))
                if (r['score']>=4 or r.get('unsupported') or r.get('premature')):
                    flag='exclude' if r.get('premature') or r.get('unsupported') else 'OK'
                    reason=(r.get('blocked') or {}).get('reason') or r.get('early_stop') or 'finished'
                    details.append((r['score'],f"| [{job}_{i}]({item.resolve()}) | {r['scene']} | {r['score']} | {flag} | {reason} |"))
            else:
                j=tasks.get(job+'_'+str(i))
                count[j[2] if j else 'missing']+=1
        valid=[s for s in results if not s.get('unsupported') and not s.get('premature')]
        n=len(plans);done=len(results)
        stats=[f'{done}/{n}',count['RUNNING'],count['PENDING'],count['missing'],done-len(valid),
            sum(bool(s['stable'])for s in valid),sum(s['verified_lift']for s in valid),
            sum(s['verified_pack']for s in valid),sum(s['verified_sponge']for s in valid),
            sum(any(v and k.startswith('4b_wipe') for k,v in s['points'].items()) for s in valid),
            max((s['score']for s in valid),default='—')]
        msg.append(f'| {name} | [{job}]({(root/"plan.json").resolve()}) | '+' | '.join(map(str,stats))+' |')
        info.append(f"| {name} | {done} | "+" | ".join(str(count[k])for k in ('requests','rejections','recovered','reached','multi'))+" |")
    msg+=['','Excluded runs had premature lid or unsupported placement authorization. All completed starts remain in the denominator. Pressure and reach tests on selected failures are for diagnosis. Compare moving-base variants on the 20 registered development starts separately.',
         '', '## Which changes actually ran','',
         'Counts are trials, each counted once per column. A model vote alone does not prove a successful action.','',
         '| Change | Finished | Requested grip | Wrist veto | Lid regained | Wrist adjusted | Multiview vote |',
         '|---|---:|---:|---:|---:|---:|---:|',*info,
         '', '## Assisted wall tests','',
         'Prior executed commands reach a saved sponge grip. Only the continuation is live. These results never count toward autonomous scores.',
         '', '| Test | Job | Handoff audit | Wipe points after handoff | Later points | Stop |',
         '|---|---:|---|---|---|---|']
    for p in sorted((H.parent/'hybrid-diagnostics').glob('wall-*/job.id')):
        root=p.parent;j=p.read_text().strip();d=root/j/'0'
        spec=read(root/'diagnostic_plan.json')
        audit=read(d/'diagnostic.json') if (d/'diagnostic.json').exists() else None
        why=tasks.get(j,[0,0,'missing'])[2].lower()
        if audit:why=audit.get('stop_reason') or 'end of window'
        verify='valid' if audit and audit.get('usable_diagnostic') else 'excluded' if audit else 'pending'
        pts=[]; late=[]
        if audit:
            for f in d.glob('run/episodes/*/*/*/events.jsonl'):
                for l in f.open():
                    if '"score_point"' not in l:continue
                    e=json.loads(l)
                    if e['type']=='score_point' and e['point'].startswith(('5a','5b','6_')) and e['sim_time_s']*50>spec['branch_tick']:
                        late.append({'5a':'lift','5b':'installed','6_':'lid closed'}[e['point'][:2]])
                    if e['type']=='score_point' and e['point'].startswith('4b') and e['sim_time_s']*50>spec['branch_tick']:
                        pts.append(e['point'].removeprefix('4b_wipe_').replace('wall_',''))
        msg.append(f"| {root.name} | [{j}]({root.resolve()}) | {verify} | {', '.join(pts) or '—'} | {', '.join(late) or '—'} | {why} |")
    msg+=['','## Runs with placement or a guard failure','','| Trial | Start | Raw /13 | Audit | Where it stopped |','|---|---:|---:|---|---|',*[v for k,v in sorted(details,reverse=True)[:28]],'',
          '## Evidence','',f'- [Base alignment]({O/"GalBot-alignment.md"})',
          f'- [Wrist request audit]({O/"GalBot-grip-audit.md"})',
          f'- [Decisions]({O.parent/"log.md"})']
    for p in sorted(O.glob('GalBot-hybrid-*.mp4'),key=lambda v:v.stat().st_mtime,reverse=True)[:3]:
        if p.with_suffix('.json').exists():
            m=read(p.with_suffix('.json')); r=m['summary']
            msg.append(f"- [Start {r['scene']} · {r['score']}/13 · {m['speed']}×]({p})")
    save_file(O/'GalBot-concurrent.md','\n'.join(msg)+'\n')
    print('\n'.join(msg[:next(i for i,z in enumerate(msg) if z.startswith('Excluded runs'))]))
if __name__=='__main__':dashboard()

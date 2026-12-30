from progress_watch import read,O,atomic
from pathlib import Path
from html import escape
S=Path('out/approach-study/confirm')
titles={'guarded':'Camera interlock','guarded2':'Pickup comparison','guarded3':'Contact validation','guarded4':'Transfer check','guarded5':'Brief alignment','guarded6':'Future hand targets','guarded7':'Four matched starts','guarded8':'Four more matched starts','guarded9':'Demonstration retrieval','guarded10':'Learned handover','guarded11':'Base motion calibration','lidhold':'22-second opening test','lidmean':'Averaged readiness','lidonly':'Lid only','handoff':'Longer contact test','inside':'First part only','front':'Approach test','hfit':'Train with robot history','hcheck':'History comparison','fullhistory':'History benchmark','repeat':'Independent repeat','stride':'Execution interval','fit':'Masked feedback training','screen':'New checkpoint preview','verify':'Confirmation','fullbase':'Original full episode','fullnew':'New full episode'}
def status():
    return read(S/'status.json') if (S/'status.json').exists() else {}
def panel(d):
    if not d:return ''
    intro=''
    if (O/'GalBot-open-then-pick.mp4').exists():
        intro='<section><h2>Earlier successful pickup on seed 42</h2><video controls muted playsinline preload="metadata" src="GalBot-open-then-pick.mp4"></video><p>Second batch, run 3 at double speed. Stable lid at 13.84 s, pickup enabled at 15.04 s, grip at 17.60 s and lift at 18.24 s. The robot pauses while holding the part. <a href="GalBot-open-then-pick-realtime.mp4">Normal speed</a> · <a href="GalBot-opening-pickup.md">Trial log</a></p></section>'
    fresh=[r for group in d['results'].values() for r in group if r.get('scene_seed') is not None]
    if fresh:
        links=' · '.join(f'<a href="GalBot-guarded{j}-all.mp4">Batch {j}</a>' for j in range(7,12) if (O/f'GalBot-guarded{j}-all.mp4').exists())
        intro='<section><h2>Matched starts</h2><p>'+fresh_text(fresh)+'</p><p><a href="GalBot-what-to-use.md">Architecture review</a> · <a href="GalBot-handle-views.jpg">Wrist views</a> · '+links+'</p></section>'+intro
    s=intro+summary(d)+f"""<section><h2>Autonomous opening and pickup</h2><p>Last local check at {escape(d['time'])}. {escape(d['status'])}. Models 0 and 3 failed the approach. Both reached the wrong side with the left hand and reached outside with the right. The chamber must face the robot squarely. Check the left gripper on the left handle and the right hand on the right edge before lifting. The first pickup is the old part inside the chamber.</p>
    <video controls muted playsinline preload="metadata" src="GalBot-approach-before-after.mp4"></video> <p>Left to right, Demo 001, failed Model 0 and coordinated run 5. Wrist images show the remaining gap at the left handle. <a href="GalBot-alignment.mp4">Compare the two failed approaches</a></p>
    <p>The recordings are aligned at 50 control steps per second. <a href="GalBot-new-openings.mp4">Longer failed previews</a> · <a href="GalBot-measured-approach.json">Measured motion on fresh runs</a></p><p><a href="GalBot-lid-retention.mp4">Earlier repeats where the lid fell back</a> · <a href="GalBot-wrist-feedback.mp4">Compare the initial trials with and without the wrist error input</a></p>"""
    if d['issues']:
        s+='<h3>Issues to review</h3><ul>'+''.join('<li>'+escape(s)+'</li>' for s in d['issues'])+'</ul>'
    s+='<p>Each preview starts from reset. The score column is reserved for completed episodes. A 1 cm part lift alone does not establish retention.</p><table><tr><th>Stage</th><th>Model</th><th>Error input</th><th>Commands per plan</th><th>First close</th><th>Lid lift</th><th>Lid milestone</th><th>Part lift</th><th>Score</th></tr>'
    for t,results in d['results'].items():
        if t in ('fit','hfit'):continue
        for r in sorted(results,key=lambda x:x['k']):
            vals=[titles[t]+' '+r.get('approach','')+' '+r.get('pickup',''),('History ' if '/hfit/' in r.get('fit','') else 'New ' if 'fit' in r else 'Original ')+str(r['model']),'Hidden' if r['hide'] else 'Present',r.get('stride',4),r['first_close'] if r['first_close'] is not None else 'None']
            vals+=[str(round(r['scores'][k],2))+' s' if k in r['scores'] else '—' for k in ('1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm')]
            vals+=[str(r['score'])+'/13' if r['complete'] else 'Preview']
            s+='<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in vals)+'</tr>'
    s+='</table><h3>Fine-tuning on 802 training episodes</h3><p>Every comparison uses the same 96-episode starting checkpoint and the same gripper objective. Within each seed, both training runs see identical examples. Validation hides wrist tracking error in both conditions.</p><table><tr><th>New model</th><th>Seed</th><th>Error hidden during training</th><th>Episodes</th><th>Updates</th><th>Order verified</th></tr>'
    for i in range(4):
        folders=sorted((S/'fit').glob(str(i)+'-*'),key=lambda p:p.stat().st_mtime)
        r={};ready=False
        if folders:
            p=folders[-1];ready=(p/'ready.json').exists()
            if (p/'progress.json').exists():r=read(p/'progress.json')
        s+=f"""<tr><td>{i}</td><td>{[81,109][i//2]}</td><td>{'50%' if i%2 else '100%'}</td><td>{r.get('episodes',0)}/802</td><td>{r.get('step',0)}</td><td>{'Yes' if ready else 'Pending'}</td></tr>"""
    s+='</table><h3>Robot history comparison</h3><p>Each history model projects changes from 8, 20, 32 and 40 control steps ago into the six disabled feedback channels. The comparison uses the same starting checkpoint, training order, seed, action loss and test interface. Both models see only the current camera frames. Five fresh runs per model are scheduled after the training orders match.</p>'
    for i in (0,1):
        folders=sorted((S/'hfit').glob(str(2*i)+'-*'),key=lambda p:p.stat().st_mtime)
        r=read(folders[-1]/'progress.json') if folders and (folders[-1]/'progress.json').exists() else {}
        s+=f"<p>History {2*i} · Seed {[81,109][i]} · {r.get('episodes',0)}/802 episodes · {r.get('step',0)} updates</p>"
    s+='<p><a href="GalBot-training-evidence.md">Methods and evidence</a> · <a href="GalBot-paper-hands.json">Trajectory errors</a> · <a href="GalBot-paper-sampling.json">Sampling analysis</a></p>'
    return s+"""<p>The supervisor retries missing jobs once. Only stable openings advance to repeated tests. The original benchmark requires two repeats with the lid milestone. Further full runs require a part lift with confirmed approach, hand placement and inside pickup. The approach tests are short diagnostics. Follow-ups end at the review point or the experiment deadline. <a href="GalBot-alerts.txt">Issue log</a></p></section>"""

def fresh_text(fresh):
    count=len(set(r['scene_seed'] for r in fresh))
    stable=sum('1b_lid_stable_open' in r['scores'] for r in fresh)
    unlocked=sum(r['permit'] is not None for r in fresh)
    early=sum(r['premature'] for r in fresh)
    lifted=sum('2_part_lifted_1cm' in r['scores'] for r in fresh)
    return (f'{len(fresh)} previews from {count} scene seeds · {stable} stable lid events · '
            f'{unlocked} pickup authorisations · {early} early · {lifted} part lifts. '
            'The first 48 trials in batches 1–6 reused seed 42. They are excluded from these counts.')
def summary(d):
    lines=[]
    fresh=[r for group in d['results'].values() for r in group if r.get('scene_seed') is not None]
    if fresh:lines.append(fresh_text(fresh))
    if (O/'GalBot-open-then-pick.mp4').exists():
        lines.append('Second pickup batch on seed 42 · runs 3 and 7 held the inside part through the end of the trial. Run 1 tipped the part without gripping it. A lift event alone is insufficient.')
    phase=S.parent/'phase'
    if (phase/'opening.json').exists():
        n=len(list((phase/'encoded').glob('*.pt')))
        lines.append(f"Opening lesson · 20,640 training examples from 802 demos. Short instruction processed for {n}/851 recordings, including 49 development demos. The other 49 remain held out.")
        if (phase/'short.json').exists():
            rows=d['results'].get('lidonly',[])
            for mode,name in (('opening','Whole instruction'),('short','Opening instruction')):
                a=[r for r in rows if r['approach']==mode]
                stable=sum('1b_lid_stable_open' in r['scores'] for r in a)
                lifted=sum('1a_lid_lifted_1cm' in r['scores'] for r in a)
                lines.append(f"{name} · {len(a)}/4 finished · {lifted} lid lifts · {stable} stable openings. Pickup disabled.")
    if (S/'lidmean.json').exists():
        a=d['results'].get('lidmean',[])
        stable=sum('1b_lid_stable_open' in r['scores'] for r in a)
        lines.append(f"Average of three readiness predictions · {len(a)}/6 finished · {stable} stable openings. Pickup disabled.")
    if (S/'lidhold.json').exists():
        a=d['results'].get('lidhold',[])
        stable=sum('1b_lid_stable_open' in r['scores'] for r in a)
        lines.append(f"Long opening tests · {len(a)}/7 finished · {stable} stable milestones. Pickup disabled. The milestone alone does not establish that the lid remained open.")
    for stage in ('guarded','guarded2','guarded3','guarded4','guarded5','guarded6','guarded7','guarded8','guarded9','guarded10','guarded11'):
        if not (S/(stage+'.json')).exists():continue
        a=d['results'].get(stage,[])
        stable=sum('1b_lid_stable_open' in r['scores'] for r in a)
        lift=sum('2_part_lifted_1cm' in r['scores'] for r in a)
        lines.append(f"{titles[stage]} · {len(a)}/{len(read(S/(stage+'.json')))} finished · {stable} stable openings · {sum(r['permit'] is not None for r in a)} enabled · {sum(r['premature'] for r in a)} early · {lift} part lifts")
    if (S/'front.json').exists():
        rows=d['results'].get('front',[])
        lines.append(f"Approach test · {len(rows)}/{len(read(S/'front.json'))} complete · trained on 802 episodes with 49 development episodes")
        for mode in ('drive','coordinated'):
            subset=[r for r in rows if r['approach']==mode]
            if not subset:continue
            lifted=sum('1a_lid_lifted_1cm' in r['scores'] for r in subset)
            stable=sum('1b_lid_stable_open' in r['scores'] for r in subset)
            name='Base only' if mode=='drive' else 'Base and arms'
            lines.append(f"{name} · {lifted}/{len(subset)} lid lifts · {stable}/{len(subset)} stable openings by 9.6 s")
        for r in sorted(rows,key=lambda x:x['k']):
            x,y,yaw=r['heading']['steps']['160'][:3]
            lines.append(f"Run {r['k']} · {r['approach']} · at 3.2 s the base moved {abs(x):.2f} m {'backward' if x<0 else 'forward'} and {abs(y):.2f} m {'left' if y>=0 else 'right'} with a {abs(yaw):.1f}° turn {'right' if yaw<0 else 'left'} from reset.")
    for stage in ('handoff','inside','screen','verify','hcheck'):
        spec=S/(stage+'.json')
        if not spec.exists():continue
        rows=d['results'].get(stage,[])
        total=len(read(spec))
        counts=[sum(k in r['scores'] for r in rows) for k in ('1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm')]
        lines.append(f"{titles[stage]} · {len(rows)}/{total} finished · {counts[0]} lid lifts · {counts[1]} opening milestones · {counts[2]} part lifts")
        if stage=='hcheck' and rows:
            for arm,desc in ((False,'Control'),(True,'With history')):
                data=[r for r in rows if ('/hfit/' in r['fit'])==arm]
                n=sum('2_part_lifted_1cm' in r['scores'] for r in data)
                lines.append(f"{desc} · {n} part lifts across {len(data)} finished runs")
    for stage in ('fullbase','fullhistory','fullnew'):
        results=d['results'].get(stage,[])
        if results:
            for r in results:
                if r['complete']:lines.append(f"{titles[stage]} · completed with {r['score']}/13 points")
        else:
            logs=list(S.glob(stage+'-*.log'))
            if not logs:continue
            last=max(logs,key=lambda p:p.stat().st_mtime)
            steps=[int(x[4:]) for x in last.read_text(errors='ignore').splitlines() if x.startswith('run ') and x[4:].isdigit()]
            if steps:lines.append(f"{titles[stage]} · last logged step {max(steps):,} of 45,000")
    for k,seed in ((0,81),(2,109)):
        matches=list((S/'hfit').glob(f'{k}-*/progress.json'))
        if not matches:continue
        r=read(max(matches,key=lambda p:p.stat().st_mtime))
        assert r['continuation_seed']==seed
        lines.append(f"Robot history · seed {seed} · {r['episodes']}/802 episodes · {r['step']:,} updates")
    lines.append('Models 0 and 3 failed the approach in the two clips. Both missed the left handle and reached outside the chamber with the right hand. Neither lifted the inside part.')
    text=['# GalBot update',d['time']+' · '+d['status'],*lines,'## Earlier alerts',*d['issues'],'[Open then pick](GalBot-open-then-pick.mp4) · [Trial log](GalBot-opening-pickup.md) · [How Demo 001 is split](GalBot-demo-001-phases.mp4) · [First pickup review](GalBot-first-part-review.md) · [Detailed results](GalBot-lab.html) · [Demo, earlier attempt and coordinated run 5](GalBot-approach-before-after.mp4)']
    atomic(O/'GalBot-update.md','\n\n'.join(text)+'\n')
    return '<section><h2>Latest results</h2><p><a href="GalBot-demo-001-phases.mp4">Watch a training demonstration with phase labels</a> · <a href="GalBot-how-training-works.md">How the models learn</a> · <a href="GalBot-lid-prompts.mp4">Two selected openings</a> · <a href="GalBot-all-8-lid-tests.mp4">All eight prompt tests</a></p>'+''.join('<p>'+escape(line)+'</p>' for line in lines)+'<a href="GalBot-update.md">Short report</a></section>'

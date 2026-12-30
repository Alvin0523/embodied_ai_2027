"""Read-only Slurm and evidence view. Snapshots are written only on explicit --save."""
from pathlib import Path
import datetime as dt, subprocess,json,time,shutil,re,sys,os,fcntl
R=Path('out/recheck')
W=Path(os.environ.get('ECM_REPORT_WORKSPACE', R/'generalist/report-workspace')).expanduser().resolve()
O=W/'outputs'
Z=dt.timezone(dt.timedelta(hours=8))
def read(p):return json.loads(p.read_text())
def save_file(path,body):
    tmp=path.with_name('.'+str(os.getpid())+'-'+path.name)
    tmp.write_text(body)
    tmp.replace(path)
def tail(p):
    if not p.is_file():return []
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-24576))
        return f.read().decode(errors='replace').splitlines()
def native_rows(tasks):
    for d in sorted((R/'g1/runs').glob('*')):
        if not (d/'job.id').exists():continue
        label=(d/'job.id').read_text().strip()
        job=tasks.get(label)
        spec=read(d/'train.json')
        target=spec['steps']
        logfile=d/f'{label}.log'
        lines=tail(logfile)
        step=next((int(m[1]) for ln in reversed(lines) if (m:=re.search(r'(\d+)/'+str(target)+r'\s+\[',ln))),0)
        loss=next((m[1] for ln in reversed(lines) if (m:=re.search(r"'loss': ([0-9.e+\-]+)",ln))),None)
        progress=d/'model'/d.name
        checkpoints=[int(p.parent.name.split('-')[-1]) for p in progress.glob('checkpoint-*/trainer_state.json')]
        saved=max(checkpoints,default=0)
        state=job[2].lower() if job else ('done' if saved>=target else 'retired' if (d/'retired.json').exists() else 'missing')
        detail=f'{max(step,saved)}/{target} · {spec["gpus"]} GPUs'
        if loss:detail+=f' · loss {loss}'
        if saved:detail+=f' · saved {saved}'
        if state=='pending':detail=job[4]
        if state=='retired':detail=read(d/'retired.json')['reason']
        if state=='missing':detail+=' · check log'
        yield dict(group=d.name,label=label,kind='native',state=state,step=step,episodes=None,
            name='NVIDIA '+d.name,detail=detail,file=str(logfile.resolve()),score=None,
            complete=state=='done',scene=None,elapsed=job[3] if job else '')
    for d in sorted((R/'g1/eval').glob('*')):
        if not (d/'job.id').exists():continue
        jid=(d/'job.id').read_text().strip()
        spec=read(d/'plan.json')
        for i,cases in enumerate(spec['groups']):
            label=f'{jid}_{i}'
            job=tasks.get(label)
            folder=d/jid/str(i)
            end=folder/'summary.json'
            log=d/f'{jid}-{i}.log'
            state='done' if end.exists() else job[2].lower() if job else 'missing'
            parts=[]
            for h,c in enumerate(cases):
                a=folder/str(h)/'summary.json';b=folder/str(h)/'progress.json'
                x=f"{read(a)['score']}/13" if a.exists() else f"{read(b)['tick']} ticks" if b.exists() else 'loading'
                parts.append(str(c['scene'])+' '+x)
            detail=' · '.join(parts) or ('batched adapter check' if spec.get('mode')=='exercise' else 'held-out predictions')
            if not parts and (R/'g1-dev/scores'/d.name/'summary.json').exists():
                stats=read(R/'g1-dev/scores'/d.name/'summary.json')['metrics']
                detail=f"{stats['windows']} windows · R {stats['equal_episode_mean']['right_xyz_mm_first4']:.1f} mm"
            if state=='pending':detail=job[4]
            if state=='missing':
                state='failed'
                detail='missing result · see log'
            yield dict(group=d.name,label=label,kind='nativeeval',state=state,step=0,episodes=None,
                name=spec['base']['variant'],detail=detail,file=str((end if end.exists() else log).resolve()),score=None,
                complete=False,scene=None,elapsed=job[3] if job else '')
def hybrid_rows(tasks):
    for d in (R/'hybrid').glob('*'):
        if not (d/'job.id').is_file():continue
        jid=(d/'job.id').read_text().strip()
        for i,spec in enumerate(read(d/'plan.json')):
            label=jid+'_'+str(i)
            job=tasks.get(label)
            folder=d/jid/str(i)
            end=folder/'summary.json'
            log=d/'logs'/f'{jid}-{i}.log'
            prog=folder/'run/progress.json'
            info=read(end) if end.is_file() else {}
            state='done' if info else job[2].lower() if job else 'missing'
            tick=info.get('steps',0)
            if info:
                detail=f"{info['score']}/13 · {tick} ticks"
                if info.get('verified_pack'):detail+=' · packed'
                if info.get('verified_sponge'):detail+=' · sponge'
                if info.get('premature'):detail+=' · early'
                if info.get('unsupported'):detail+=' · unsupported'
                if info.get('blocked'):detail+=' · '+info['blocked']['reason']
            elif state=='running':
                tick=read(prog)['tick'] if prog.exists() else 0
                hits=[]
                f=next((folder/'run').glob('episodes/*/env_0000/episode_000000/events.jsonl'),None)
                if f:
                    with f.open('rb') as data:
                        for line in data:
                            if b'score_point' in line:
                                try:r=json.loads(line)
                                except ValueError:continue
                                if r.get('type')=='score_point':hits.append(r['point'])
                detail=f"{tick}/{spec['steps']} ticks · {len(set(hits))}/13 live" if tick else "loading"
                if hits:detail+=' · '+hits[-1]
            elif state=='pending':detail=job[4]
            else:detail='check log'
            yield dict(group=d.name,label=label,kind='hybrid',state=state,step=tick,episodes=None,
               name=f"H {d.name} · {spec['scene']}",detail=detail,file=str((end if info else log).resolve()),
               score=info.get('score'),complete=info.get('complete',False),scene=spec['scene'],elapsed=job[3] if job else '')

def diagnostic_rows(tasks):
    for d in (R/'hybrid-diagnostics').glob('*'):
        if not (d/'job.id').is_file():continue
        label=(d/'job.id').read_text().strip()
        job=tasks.get(label)
        spec=read(d/'diagnostic_plan.json')
        folder=d/label/'0'
        end=folder/'diagnostic.json'
        log=d/f'{label}.log'
        progress=folder/'run/progress.json'
        tick=read(progress)['tick'] if progress.exists() else 0
        detail='checking handoff' if not tick else f"{tick}/{spec['steps']} ticks · assisted"
        state='done' if end.exists() else job[2].lower() if job else 'failed'
        if end.exists():
            row=read(end)
            if row.get('usable_diagnostic'):
                names=[a['contact'].replace('4b_wipe_','') for a in row.get('offline_contacts',[]) if a['complete_support']]
                detail=('supported contact '+', '.join(names)) if names else 'no supported contacts'
            else:detail='rejected handoff'
            if row.get('stop_reason'):detail+=' · '+row['stop_reason']
        elif state=='failed':detail='failed before diagnostic · see log'
        elif state=='pending':detail=job[4]
        yield dict(group=d.name,label=label,kind='assist',state=state,step=tick,episodes=None,
               name=f"Assisted {d.name}",detail=detail,file=str((end if end.exists() else log).resolve()),
               score=None,complete=False,scene=None,elapsed=job[3] if job else '')

def collect():
    jobs=subprocess.check_output(['squeue','-h','-r','-u',os.environ['USER'],'-o','%i|%j|%T|%M|%R|%b'],text=True)
    now=dt.datetime.now(Z).strftime('%d %b %H:%M:%S SGT')
    tasks={x.split('|')[0]:x.split('|') for x in jobs.splitlines() if 'gpu' in x}
    busy=sum(int(x[5].split(':')[-1]) for x in tasks.values() if x[2]=='RUNNING')
    rows=[]
    for d in sorted(R.glob('night-generalist-*')):
        if not (d/'job.id').is_file():continue
        j=(d/'job.id').read_text().strip()
        for i,s in enumerate(read(d/'plan.json')):
            folder=d/j/str(i)
            label=j+'_'+str(i)
            job=tasks.get(label)
            logfile=d/'logs'/f'{j}-{i}.log'
            logs=tail(logfile)
            end=folder/'summary.json';prog=folder/'progress.json'
            info=read(end) if end.exists() else (read(prog) if prog.exists() else {})
            kind='test' if s.get('kind')!='fit' else ('check' if 'smoke' in d.name else 'train')
            if 'partition' in s and 'new_windows' in s:kind='features'
            if s.get('kind')=='dev':kind='dev'
            if s.get('kind')=='pair':kind='pair'
            if s.get('kind')=='render':kind='render'
            if s.get('kind') in ('late','reset-check') or (s.get('official') is False and 'split' in s and 'steps' in s):kind='late'
            state='done' if end.exists() else job[2].lower() if job else 'missing'
            step=info.get('step',0);ep=info.get('episodes',0)
            if kind=='train':
                metrics=info.get('dev')
                if not metrics:
                    stages=list(folder.glob('epoch-*.json'))
                    if stages:
                        metrics=read(max(stages,key=lambda path:path.stat().st_mtime)).get('dev')
                for ln in reversed(logs):
                    if ln.startswith('update '):
                        step=max(step,int(ln.split()[1]))
                        break
                detail=f'{ep}/802 demos · {step} steps'
                if metrics and not (info.get('dev_is_missing_sensors') or s.get('use_world')):detail+=f" · {metrics['all']['right_mm']:.1f} mm"
            elif kind=='features':
                detail=(f"{len(s['episodes'])} episodes · {s['new_windows']} windows" if end.exists()
                        else f"{info.get('completed',0)}/{len(s['episodes'])} episodes")
            elif kind=='dev' and s.get('study')=='modality':
                detail='980 queries × 7 input conditions' if end.exists() else 'testing input sensitivity'
            elif kind=='dev':
                detail=(f"{info.get('windows')} windows · {info.get('right_mm',0):.1f} mm" if end.exists() else 'scoring dev set')
            elif kind=='pair':
                pieces=[]
                for side,item in enumerate(s['cases']):
                    child=folder/str(side)/'summary.json'
                    splitlogs=tail(folder/f'scene-{side}.log')
                    frame=next((int(x.split()[1]) for x in reversed(splitlogs) if re.fullmatch('run [0-9]+',x)),0)
                    if any('Traceback' in x for x in splitlogs[-15:]):msg='check log'
                    elif child.exists():msg=str(read(child)['score'])+'/13'
                    else:msg=str(frame)+' ticks'
                    pieces.append(str(item['scene'])+' '+msg)
                detail=' · '.join(pieces)
            elif kind=='late':detail=f"{s['steps']} steps · restored {s['split']} start · no official credit"
            elif kind=='render':detail='training observations rendered' if end.exists() else 'checking camera alignment'
            elif kind=='test':
                t=next((int(ln.split()[1]) for ln in reversed(logs) if re.fullmatch('run [0-9]+',ln)),0)
                detail=f"{info['score']}/13 · {info['steps']} ticks" if end.exists() else f"{t}/{s['steps']} ticks"
            else:detail='gradients and reload' if end.exists() else 'self-test'
            if not end.exists() and job and job[2]=='PENDING':
                detail=job[4]
                if 'Held' in job[4]:state='held'
            if state=='missing' or not end.exists() and any('Traceback' in ln for ln in logs[-22:]):
                detail='check log'
            if state=='running' and logfile.exists() and time.time()-logfile.stat().st_mtime>390:detail+=' (stale log)'
            retired=d/'retired.json'
            if not end.exists() and retired.exists() and not job:
                rec=read(retired)
                state='retired'
                detail=rec.get('reason','retired') if i==0 else rec.get('other','replaced')
            desc=s.get('name',s.get('variant','model'))
            if kind=='test':desc+=f" · {s['scene']} · {s['rate']} Hz"
            rows.append(dict(group=d.name,label=label,kind=kind,state=state,step=step,episodes=ep,
                    name=desc,detail=detail,file=str((end if end.exists() else logfile).resolve()),
                    score=info.get('score'),complete=info.get('complete',False),scene=info.get('scene'),
                    elapsed=job[3] if job else ''))
    rows.extend(native_rows(tasks))
    rows.extend(hybrid_rows(tasks))
    rows.extend(diagnostic_rows(tasks))
    return dict(stamp=now,busy=busy,running=sum(r['state']=='running' for r in rows),
        waiting=sum(r['state']=='pending' for r in rows),rows=sorted(rows,key=lambda r:(int(r['label'].split('_')[0]),-int((r['label']+'_0').split('_')[1])),reverse=True))
def compact(rows):
    """Keep the full JSON for analysis. Group only waiting array elements on screen."""
    pending={}
    result=[]
    for r in rows:
        if r['kind']=='hybrid' and r['state']=='pending' and r['group'].startswith('panel-'):
            pending.setdefault(r['group'],[]).append(r)
        else:
            result.append(r)
    for group,part in pending.items():
        first=part[0]
        result.append(dict(first,label=first['label'].split('_')[0],name=group,
            file=str((R/'hybrid'/group/'plan.json').resolve()),detail=f"{len(part)} queued · {first['detail']}"))
    return result
def best_preview(rows):
    saved=[r for r in rows if r['kind']=='hybrid' and r['state']=='done'
           and r.get('score') is not None and 'unsupported' not in r['detail'] and ' · early' not in r['detail']]
    return max(saved,key=lambda r:r['score'],default=None)
def terminal(status):
    size=shutil.get_terminal_size()
    def out(t):print(t[:size.columns-1])
    out('GalBot   Hybrid and GR00T   '+status['stamp'])
    out(f"{status['busy']}/10 GPUs active   {status['running']} workers   {status['waiting']} pending   |   separate scores")
    out('Job        state      model / start              demos · update · error')
    rows=compact(status['rows'])
    best=best_preview(rows)
    if best:out(f"Best hybrid from reset   {best['score']}/13    start {best['scene']}   {best['label']}   {'full' if best['complete'] else 'preview'}")
    for r in sorted(rows,key=lambda r:dict(running=0,missing=2,pending=1,done=3).get(r['state'],4))[:max(4,size.lines-7)]:
        title=r['name'].replace('native16-','N-').replace('pilot96-','P-').replace('native-flow-gradient-reload-','check-')
        detail=r['detail'].replace(' demos','').replace(' steps','').replace(' ticks','')
        out(f"{r['label']:<10} {r['state']:<9} {title[:27]:<27}  {detail}")
    out('Expert clip and evidence in outputs/GalBot-team-status.md')
def publish(s):
    O.mkdir(parents=True,exist_ok=True)
    text=['# GalBot · active hybrid and single-policy results','',f"**{s['stamp']}** · {s['busy']} of 10 account GPUs active · {s['running']} workers running · {s['waiting']} queued",'',
       '[Hybrid plan](GalBot-Hybrid-plan.md) · [GR00T plan](GalBot-G1-plan.md) · [Decision log](../log.md) · [Expert wipe demonstration](GalBot-train-349-sponge.mp4) · [Independent review]('+str((R/'generalist-audit').resolve())+')','',
       'Hybrid H uses learned skills plus explicit stage checks and geometric feedback. Native GR00T predicts all robot commands. Live points are provisional. Evaluation from a reset and experiments starting partway through an episode are reported separately. A preview covers only the indicated ticks.','']
    best=best_preview(s['rows'])
    if best:
        text.extend([f"**Best saved hybrid from reset** · [{best['score']}/13 on start {best['scene']}]({best['file']}) · {'full episode' if best['complete'] else 'preview'}",''])
    if (O/'GalBot-101104-0-evidence.json').exists():
        text.extend(['[First verified 13/13 at 5×](GalBot-hybrid-101104-0-0-8178-5x.mp4) · [Close the lid in real time](GalBot-hybrid-101104-0-7500-8178-1x.mp4) · [Score events and hashes](GalBot-101104-0-evidence.json)','',
                     'Job 101104_0 on development start 3541 reached all 13 points and terminated normally in 163.56 simulated seconds. This is an individual hybrid run. The final video frame holds for 1.6 seconds to display the last score event.',''])
    elif (O/'GalBot-hybrid-97640-0-0-5000-5x.mp4').exists():
        text.extend(['[Watch start 3541 at 5×](GalBot-hybrid-97640-0-0-5000-5x.mp4) · 8/13 including the floor and two walls. The robot stopped during alignment.',''])
    notes=R/'generalist/notes.md'
    if notes.exists():text.extend(['<details><summary>Earlier model review and development notes</summary>','',notes.read_text().strip(),'','</details>',''])
    for name,label in [('hybrid','Hybrid · from reset'),('assist','Assisted wipe development · excluded from autonomous scores'),('native','NVIDIA full fine-tunes'),('nativeeval','Native NVIDIA policy checks'),('train','Training'),('test','Model-only simulation'),('pair','Two independent simulations per GPU'),('dev','All development windows'),('features','Additional training observations'),('render','Rendering training observations'),('late','Restored states, excluded from reset scores'),('check','Training pipeline checks')]:
        rs=compact([r for r in s['rows'] if r['kind']==name])
        if not rs:continue
        text+=['## '+label,'','| Worker | Model or start | Status | Latest evidence |','|---|---|---|---|']
        for r in rs:
            text.append(f"| [{r['label']}]({r['file']}) | {r['name']} | {r['state']} | {r['detail']} |")
        text+=['']
    text+=['Training coverage counts completed groups of episodes. A training step is an optimizer update. A simulation tick is 20 ms. The last value in millimeters is the latest saved development error for the right wrist across the first four predicted steps. It carries no task points.','']
    report='\n'.join(text);history=O/'team-reports'
    history.mkdir(exist_ok=True)
    save_file(O/'GalBot-team-status.md',report)
    save_file(O/'GalBot-team-status.json',json.dumps(s,indent=2))
    save_file(history/(dt.datetime.now(Z).strftime('%Y%m%d-%H%M')+'.md'),report)
    with (W/'log.md').open('ab') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        src=Path('log.md').read_bytes();dst=(W/'log.md').read_bytes()
        if src.startswith(dst):h.write(src[len(dst):])
        elif not dst.startswith(src):print('Log branches differ, review manually')
if __name__=='__main__':
    s=collect();terminal(s)
    if sys.argv[1:]==['--save']:publish(s)

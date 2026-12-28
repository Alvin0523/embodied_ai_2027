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
            if s.get('kind')=='late':kind='late'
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
                if metrics:detail+=f" · {metrics['all']['right_mm']:.1f} mm"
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
            if not end.exists() and job and job[2]=='PENDING':detail=job[4]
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
    return dict(stamp=now,busy=busy,running=sum(r['state']=='running' for r in rows),
        waiting=sum(r['state']=='pending' for r in rows),rows=sorted(rows,key=lambda r:(int(r['label'].split('_')[0]),-int(r['label'].split('_')[1])),reverse=True))
def terminal(status):
    size=shutil.get_terminal_size()
    def out(t):print(t[:size.columns-1])
    out('GalBot   GR00T generalist   '+status['stamp'])
    out(f"{status['busy']}/8 GPUs active   {status['running']} workers   {status['waiting']} pending   |   policy only")
    out('Job        state      model / start              demos · update · error')
    for r in sorted(status['rows'],key=lambda r:dict(running=0,missing=1,pending=2,done=3).get(r['state'],4))[:max(4,size.lines-6)]:
        title=r['name'].replace('native16-','N-').replace('pilot96-','P-').replace('native-flow-gradient-reload-','check-')
        detail=r['detail'].replace(' demos','').replace(' steps','').replace(' ticks','')
        out(f"{r['label']:<10} {r['state']:<9} {title[:27]:<27}  {detail}")
    out('Expert clip and evidence in outputs/GalBot-team-status.md')
def publish(s):
    O.mkdir(parents=True,exist_ok=True)
    text=['# GalBot · generalist results','',f"**{s['stamp']}** · {s['busy']} of 8 account GPUs active · {s['running']} policy workers running · {s['waiting']} queued",'',
       '[Current plan](GalBot-team-plan.md) · [Decision log](../log.md) · [Expert wipe demonstration](GalBot-train-349-sponge.mp4) · [Independent review]('+str((R/'generalist-audit').resolve())+')','',
       'Each candidate uses one GR00T action expert. Its output supplies both wrist poses, both finger commands and four wheel speeds. Scores below come from an uninterrupted reset. Any result shorter than a complete episode is a preview. The earlier controller tests and assisted handoffs are archived separately.','']
    notes=R/'generalist/notes.md'
    if notes.exists():text.extend([notes.read_text().strip(),''])
    for name,label in [('train','Training'),('test','Model-only simulation'),('pair','Two independent simulations per GPU'),('dev','All development windows'),('features','Additional training observations'),('render','Rendering training observations'),('late','Restored states, excluded from reset scores'),('check','Training pipeline checks')]:
        rs=[r for r in s['rows'] if r['kind']==name]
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


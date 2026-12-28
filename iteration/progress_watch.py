"""Local supervision for the post-drift experiments. One Slurm array at a time after initial dependencies."""
import json,subprocess,datetime,os,fcntl,time,traceback,html
from pathlib import Path
R=Path('out/contact-policy')
F=Path('out/feedback')
O=Path(Path('out/galbot-live/report-path').read_text().strip()).parent
def atomic(p,s):
 t=p.with_suffix('.new');t.write_text(s);t.replace(p)
def read(p):return json.loads(p.read_text())
def summaries(root):return [read(p) for p in sorted((root/'results').glob('*/summary.json'))]
def submit(name,script,n,params):
 marker=R/(name+'.id')
 if marker.exists():return
 cmd=['sbatch','--parsable','-p','raus','-c','8','--mem=78G','--time=00:25:00','--gres=gpu:1',f'--array=0-{n-1}%{min(8,n)}','-J','ct-'+name,'-o',str(R/'logs'/(name+'-%A-%a.log')),script,*map(str,params)]
 assert 1<=n<=8
 val=subprocess.check_output(cmd,text=True,timeout=30).strip().split(';')[0]
 assert val.isdigit()
 atomic(marker,val)
 print('launched',name,val,flush=True)
def status():
 q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-r','-h','-o','%i|%j|%T|%b|%R'],text=True,timeout=25).splitlines()
 jobs=[x.split('|') for x in q if len(x.split('|'))==5]
 # Wait on all queued/running GPU work except jobs explicitly held by the user.
 busy=any('gpu' in t and 'JobHeldUser' not in r for i,j,s,t,r in jobs)
 running=sum(1 for _,j,s,_,_ in jobs if j.startswith(('ct-','fb-')) and s=='RUNNING')
 fb=summaries(F); ct=summaries(R)
 first=[x for x in ct if x['pool']=='pilot96']
 larger=[x for x in ct if x['pool']=='alltrain']
 now=datetime.datetime.now(datetime.timezone.utc)
 deadline=float(Path('out/galbot-live/deadline').read_text())
 def trained(pool):return all((R/'models'/f'{pool}-{i}.json').exists() for i in range(4))
 state='Comparing wrist feedback and absolute targets'
 if trained('pilot96'):state='Testing pickup from camera and joint observations'
 if len(first)>=8:state='Checking generalization across assisted starts'
 if trained('alltrain'):state='Checking the 802-episode pickup specialist'
 stop=(R/'STOP').exists() or (F/'STOP').exists() or time.time()+1800>=deadline
 if stop:state='New launches disabled'
 elif not busy:
    if len(fb)!=8 or not trained('pilot96') or len(first)<8:
        state='Check incomplete trials and scheduler logs'
    elif len(first)<16:
        submit('new-starts','pilot/contact-eval.sh',8,['pilot96',68,778])
    elif len(first)<24:
        submit('additional','pilot/contact-eval.sh',8,['pilot96',377,130])
    elif not trained('alltrain'):
        valid=[x for x in first if x['valid']]
        if len(valid)>=4 and any(x['clipped_ticks']==0 and x['close_ticks']>=4 for x in valid):
            state='Expanding the dedicated pickup diagnostic to all training episodes'
            submit('largefit','pilot/contact-fit.sh',4,['alltrain'])
        else:state='Review pickup alignment before expanding'
    elif len(larger)<8:submit('large-eval','pilot/contact-eval.sh',8,['alltrain',1,18])
    elif len(larger)<16:submit('large-next','pilot/contact-eval.sh',8,['alltrain',68,778])
    elif len(larger)<24:submit('large-more','pilot/contact-eval.sh',8,['alltrain',377,130])
    else:state='Review video evidence and select next intervention'
 safe=[x for x in ct if x['valid']]
 def score(x,p):return int(p in x['scores'])
 rows=''
 for m in ('absolute','feedback'):
    a=[x for x in fb if x['mode']==m and x['condition']=='autonomous']
    b=[x for x in fb if x['mode']==m and x['condition']=='assisted' and x['valid']]
    rows+=f"""<tr><td>{m.title()}</td><td>{len(a)}/2</td><td>{sum(score(x,'1b_lid_stable_open') for x in a)}</td><td>{sum(score(x,'2_part_lifted_1cm') for x in a)}</td><td>{len(b)}</td><td>{sum(score(x,'2_part_lifted_1cm') for x in b)}</td><td>{sum(x['clipped_ticks'] for x in a+b)}</td></tr>"""
 ctr=''
 for name in ['pilot96','alltrain']:
    for m in ('state','wrist'):
        group=[x for x in ct if x['mode']==m and x['pool']==name]
        a=[x for x in group if x['valid']]
        ctr+=f"""<tr><td>{'96' if name=='pilot96' else '802'} · {'Joints' if m=='state' else 'Joints + wrist RGB'}</td><td>{len(group)}</td><td>{len(a)}</td><td>{sum(x['close_ticks']>=4 for x in a)}</td><td>{sum(score(x,'2_part_lifted_1cm') for x in a)}</td><td>{sum(x['inspect_lift'] for x in a)}</td><td>{sum(x['clipped_ticks'] for x in a)}</td></tr>"""
 stamp=now.strftime('%d %b %Y %H:%M UTC')
 body=f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><meta http-equiv=refresh content=30><title>GalBot validation</title>
<style>body{{max-width:1040px;padding:3vw;margin:auto;color:#143648;background:#edf3f4;font:16px/1.55 system-ui}}b,a{{color:#016452}}h1{{line-height:1.2}}section{{border-radius:14px;padding:18px 24px;overflow:auto;background:white;margin:20px 0}}table{{width:100%;border-collapse:collapse;text-align:left}}td,th{{padding:8px 9px;border-bottom:1px solid #ddeaed}}th{{background:#ecf4f3}}h2{{margin-top:0}}video{{width:100%}}</style>
<b>ECM 2027 · HTX · {stamp}</b><h1>{state}</h1><p>{running} running experiment workers · {len(fb)} of 8 feedback previews · {len(ct)} pickup diagnostics · {len(safe)} valid assisted starts</p>
<section><h2>Coordinated GR00T features and wrist feedback</h2><table><tr><th>Mode</th><th>From reset</th><th>Stable lid</th><th>Part lift</th><th>Valid assisted</th><th>Assisted lift</th><th>Limited ticks</th></tr>{rows}</table>
<p>Each seed uses the same trained weights for both modes. The feedback branch adds a learned correction to a predicted absolute target. A limited tick means at least one wrist coordinate would have left its training range. Both modes enforce bounds.</p></section>
<section><h2>Isolated right-hand pickup</h2><table><tr><th>Training episodes · inputs</th><th>Runs</th><th>Valid</th><th>Close</th><th>1 cm</th><th>Review</th><th>Limited ticks</th></tr>{ctr}</table>
<p>These short specialists use joint and last-action feedback. The visual variant adds the current and earlier wrist image. All start with recorded training commands. Only starts with a stable lid and no previous lift qualify. Counts after Valid use valid starts only. Review means the right hand received at least four close commands before a height event. Video must still show controlled grasp and retention. No assisted run counts as an autonomous score.</p></section>
<a href="GalBot-training-plan.html">Training plan and earlier evidence</a> · <a href="GalBot-progress.json">Detailed trials</a>"""
 for filename,label in [('GalBot-feedback.mp4','Feedback from reset'),('GalBot-wrist.mp4','Assisted wrist comparison')]:
    if (O/filename).is_file():body+=f'<section><h2>{label}</h2><video controls muted preload=metadata src="{filename}"></video></section>'
 atomic(O/'GalBot-progress.json',json.dumps(dict(updated=stamp,state=state,running=running,feedback=fb,pickup=ct),indent=1))
 atomic(O/'GalBot-progress.html',body+'</html>')
 print(stamp,state,running,len(fb),len(ct),flush=True)
 return stop
if __name__=='__main__':
 lock=open(R/'watch.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
    try:
        if status():break
    except Exception:traceback.print_exc()
    time.sleep(20)

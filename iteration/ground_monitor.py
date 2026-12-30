"""Count only completed simulator trials. Run independent confirmation before long episodes."""
import datetime,fcntl,json,os,subprocess,time,traceback
from pathlib import Path
R=Path('out/grounded')
status_file=Path(Path('out/galbot-live/report-path').read_text().strip())
labels={'control':'Earlier GR00T policy','split':'Earlier arms + visual controller','native':'Native flow + visual controller'}
def read(p):return json.loads(p.read_text())
def write(p,d):
    t=p.with_suffix('.writing')
    t.write_text(d)
    t.replace(p)
def score(rows):
    return tuple(sum(int(x['points'][key]) for x in rows) for key in ['2_part_lifted_1cm','1b_lid_stable_open','1a_lid_lifted_1cm'])
def choose(pre):
    if min(map(len,pre.values()))<6:return None
    candidates=[k for k in ('native','split') if score(pre[k])>score(pre['control']) and (score(pre[k])[0] or score(pre[k])[1]>=2)]
    return max(candidates,key=lambda k:score(pre[k]),default=None)
def submit(stage,kind,seed,trials,steps):
    marker=R/f'{stage}-{seed}.id'
    if marker.exists():return
    cmd=['sbatch','--parsable','-p','raus','--time=04:00:00','--gres=gpu:1','--mem=84G','-c','10','-J','gv-'+stage,
         '-o',str(R/'logs'/f'{stage}-%j.log'),'pilot/gpu-ground.sh','eval',kind,str(seed),str(trials),str(steps)]
    jid=subprocess.check_output(cmd,text=True,timeout=30).strip().split(';')[0]
    assert jid.isdigit()
    write(marker,jid)
    print('Queued',kind,stage,seed,jid,flush=True)
def check(dispatch=True):
    q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-r','-o','%j|%T|%b|%R'],text=True,timeout=25).splitlines()
    live=[x for x in q if x.startswith('gv-')]
    used=sum(int(x.split('|')[2].split(':')[-1]) for x in q if 'gpu:' in x and 'JobHeld' not in x)
    pre={k:[] for k in labels};confirm=[];full=[]
    pending=[]
    for f in sorted((R/'eval').glob('*/config.json')):
        cfg=read(f);d=f.parent
        results=[read(p) for p in sorted(d.glob('trial-*/diagnostics.json')) if p.stat().st_size]
        if cfg['steps']==1500:pre[cfg['kind']].extend(results)
        elif cfg['steps']==3000:confirm.extend(results)
        else:full.extend(x for x in results if x['complete'])
        if len(results)<cfg['trials']:pending.append(d.name)
    winner=choose(pre)
    running=sum('|RUNNING|' in x for x in live)
    state='Screening · six fresh resets per design'
    stop=False
    if not live and not pending and min(map(len,pre.values()))>=6:
        if winner is None:
            state='Screen finished · no challenger cleared the promotion criteria';stop=True
        elif len(confirm)<8:
            state='Confirmation · '+labels[winner]
            if dispatch and used<=6:
                for seed in (27,42):submit('confirm',winner,seed,4,3000)
        elif score(confirm)[0]==0 and score(confirm)[1]<3:
            state='Confirmation finished · insufficient repeatability';stop=True
        elif len(full)<2:
            state='Full evaluation · '+labels[winner]
            if dispatch and used<=6:
                for seed in (27,42):submit('full',winner,seed,1,45000)
        else:state='Full evaluation complete';stop=True
    elif live and any(x.startswith('gv-confirm') for x in live):state='Fresh confirmation trials'
    elif live and any(x.startswith('gv-full') for x in live):state='Full evaluations'
    elif not live:state='Interrupted · check missing results and Slurm logs'
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%d %b %Y %H:%M:%S UTC')
    report=dict(time=now,status=state,workers=live,previews=pre,winner=winner,confirmation=confirm,full=full,incomplete=pending)
    write(R/'status.json',json.dumps(report,indent=1))
    def row(label,items):
        lift,stable,raised=score(items)
        speed=round(sum(x['speed'] for x in items)/len(items),3) if items else '—'
        return f'<tr><td>{label}</td><td>{len(items)}</td><td>{raised}</td><td>{stable}</td><td>{lift}</td><td>{speed}</td></tr>'
    body=''.join(row(labels[k],pre[k]) for k in labels)+row('New resets',confirm)+row('Full episodes',full)
    page=f"""<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=refresh content=40><meta name=viewport content="width=device-width,initial-scale=1"><title>GalBot evaluation</title>
<style>body{{font:17px/1.5 system-ui;max-width:990px;background:#f4f6f4;color:#173443;margin:auto;padding:4vw}}b,small{{color:#006956}}section{{padding:20px;background:white;border-radius:12px;margin:18px 0;overflow:auto}}table{{width:100%;text-align:left;border-collapse:collapse}}th,td{{padding:10px;border-bottom:1px solid #d4e0dc}}</style>
<small>GALBOT · GR00T N1.7 · HTX</small><h1>{state}</h1>Updated {now} · {running} running workers · {len(live)-running} pending
<section><table><tr><th>Policy</th><th>Runs</th><th>1 cm lift</th><th>Stable lid</th><th>Part lift</th><th>Base m/s</th></tr>{body}</table><p>Only completed trials count. Base speed is the average magnitude of the first seven seconds of translation commands. Each screen covers 30 simulated seconds. Confirmation covers 60 seconds.</p></section>
<section><b>Full scores</b> · {[x['score'] for x in full] or 'No new completed episodes'}<p>Previous best 2/13. A lid lift is separate from a part grasp. Camera and body motion drive the controller. Scoring flags are read only after an episode.</p></section>
<section><b>Promotion rule</b><p>Rank by part lifts, then stable openings, then 1 cm lifts. A challenger must beat the earlier policy and obtain at least two stable openings or a part lift. Eight new trials must then produce at least three stable openings or one part lift before full evaluation.</p><p>Training uses future wrist waypoints and approximate phase labels. The simulator is the check on those approximations. The screen is too small to establish statistical superiority.</p></section></html>"""
    write(status_file,page)
    print(now,state,running,{k:(len(v),score(v)) for k,v in pre.items()},flush=True)
    return stop
if __name__=='__main__':
    lock=open(R/'monitor.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (R/'STOP').exists() and time.time()<float(Path('out/galbot-live/deadline').read_text()):
        try:
            if check():break
        except Exception:traceback.print_exc()
        time.sleep(30)

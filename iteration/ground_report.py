"""Separate replay-assisted pickup, image probe and autonomous screen evidence."""
from ground_monitor import read,write,R,labels,score,status_file
import datetime,time,subprocess
out=status_file.with_name('GalBot-comparison.html')
def report():
    auto={k:[] for k in labels}
    probes={k:[] for k in labels}
    checks=[]
    for p in R.glob('eval/*/trial-*/diagnostics.json'):
        k=read(p.parent.parent/'config.json')
        if k['steps']!=1500:continue
        auto[k['kind']].append(read(p))
        if p.with_name('gate.json').exists():checks.append(read(p.with_name('gate.json')))
    for p in R.glob('assisted/*/assisted.json'):
        a=read(p)
        probes[a['kind']].append(a)
    rows=''
    for k,name in labels.items():
        a=auto[k]
        b=probes[k]
        good=[x for x in b if x['valid']]
        n=len(good)
        lift,stable,raised=score(a)
        rows+=f'<tr><td>{name}</td><td>{len(a)}/6</td><td>{raised}</td><td>{stable}</td><td>{lift}</td><td>{len(b)}/2</td><td>{n}</td><td>{sum(x["attempted_close_ticks"]>0 for x in good) if n else "—"}</td><td>{sum(x["lift_after_switch"] for x in good) if n else "—"}</td></tr>'
    hits=sum(x['stable'] is not None for x in checks)
    misses=sum(x['stable'] is not None and x['trigger'] is None for x in checks)
    false=sum(x['stable'] is None and x['trigger'] is not None for x in checks)
    early=sum(x['stable'] is not None and x['trigger'] is not None and x['trigger']<x['stable'] for x in checks)
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S UTC · %d %b %Y')
    done=sum(map(len,probes.values()))
    live=subprocess.check_output(['squeue','-j','83862','-h','-o','%T'],text=True,stderr=subprocess.DEVNULL).splitlines() if done<6 else []
    state='Complete' if done==6 else f"{live.count('RUNNING')} pickup workers running" if live else 'Check scheduler for incomplete probes'
    write(out,f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=30><meta name=viewport content="width=device-width,initial-scale=1"><title>GalBot comparison</title>
<style>body{{font:17px/1.5 system-ui;color:#13324a;background:#f0f5f7;margin:auto;max-width:1080px;padding:4vw}}section{{border-radius:14px;padding:20px;background:white;margin:20px 0;overflow:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid #dde4eb;text-align:left}}th{{background:#e5f3ef}}td:nth-child(6),th:nth-child(6){{border-left:3px solid #aac8ca}}b,a{{color:#006452}}video{{width:100%}}</style>
<b>GALBOT / GR00T N1.7</b><h1>Can the policy open the lid and lift the part?</h1>{now} · {state}
<section><table><tr><th>Controller</th><th colspan=4>Autonomous · 30 s</th><th colspan=4>Assisted pickup · 42 s</th></tr>
<tr><th></th><th>Runs</th><th>1 cm</th><th>Stable</th><th>Part lift</th><th>Runs</th><th>Valid</th><th>Close</th><th>Part lift</th></tr>{rows}</table>
<p>Each autonomous trial starts from reset. Independent resets can vary. These short previews do not establish a full score.</p>
<p>Assisted trials replay 8.56 seconds of training demonstration 1. Only starts with a stable opening and no prior part lift count. Close means the policy commanded the right gripper to close at least once. A lift requires separate scoring evidence.</p></section>
<section><b>Camera handoff check</b><p>Across {len(checks)} completed videos, the camera probe missed {misses} of {hits} stable openings, triggered too early on {early}, and triggered on {false} runs without a stable opening. It runs offline only.</p></section>
<section><b>First reset of each design · 12 s</b><video controls muted preload=metadata src="GalBot-architecture.mp4"></video><a href="GalBot-live.html">Autonomous benchmark details</a></section>""")
    print(now,done,len(checks),state,flush=True)
    return done==6 and len(checks)==18
if __name__=='__main__':
    for i in range(240):
        try:
            if report():break
        except Exception as e:print(e,flush=True)
        time.sleep(20)

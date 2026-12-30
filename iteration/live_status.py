import os,html
from pathlib import Path
def publish(report):
    if 'LIVE_REPORT' not in os.environ:return
    dst=Path(os.environ['LIVE_REPORT'])
    t=report
    rows=''.join(f"<tr><td>{name}</td><td>{s['stable']} / {s['n']}</td><td>{s['lift']} / {s['n']}</td><td>{s['close']} / {s['n']}</td></tr>" for name,s in t['leading_previews'].items())
    stat=''.join(f'<li>{html.escape(name)} · {state}</li>' for name,state in t['workers'].items())
    best=max(t['full_scores'].values(),default=None)
    page=f"""<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=refresh content=60><meta name=viewport content="width=device-width,initial-scale=1"><title>GalBot live progress</title>
<style>body{{font:17px/1.5 system-ui;max-width:960px;margin:auto;padding:4vw;background:#f3f6f3;color:#172c3c}}header,b{{color:#006958}}section{{background:white;border-radius:12px;padding:18px;margin:15px 0}}h1{{margin:.3em 0}}table{{width:100%;text-align:left}}th,td{{border-bottom:1px solid #dae1e6;padding:6px}}li{{margin:4px}}</style>
<header>HTX · GR00T N1.7 · GALBOT</header><h1>{html.escape(t['status'])}</h1>
Last check <b>{t['checked']}</b> · {t['remaining_hours']} hours remaining. This local page refreshes every minute. If the timestamp is over three minutes old, check the supervisor.
<section><b>{t['running_gpus']} project GPUs running</b> · {t['reserved_including_pending']} including queued jobs · {t['other_gpu_use']} other GPUs in use
<p>Validated {t['validated']} / 900 episodes. Feature caches for {t['features']} episodes. Test episodes stay separate.</p>
Previous loss comparison · {t['earlier_stable']} stable openings from {t['earlier_trials']} completed trials.
<ul>{stat}</ul>New workers finished · {t['finished']} &nbsp; Failed jobs · {len(t['failures'])}</section>
<section><b>New full runs · {len(t['full_scores'])}</b><p>Best completed score · {str(best)+'/13' if best is not None else 'Awaiting first full evaluation'}</p>Historical best · 2/13. Opening alone does not establish grasping.</section>
<section><b>Leading training previews</b><table><tr><th>Run</th><th>Stable lid</th><th>Part lifted</th><th>Close command</th></tr>{rows}</table>Short previews are separate from completed 45,000-step or naturally terminated evaluations. A sustained close command is a diagnostic, not a verified grasp.</section></html>"""
    tmp=dst.with_suffix('.pending')
    tmp.write_text(page)
    tmp.replace(dst)

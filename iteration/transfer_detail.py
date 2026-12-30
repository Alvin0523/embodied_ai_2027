"""Report the full benchmark separately from the short assisted and autonomous trials."""
from pathlib import Path
import re,json
from progress_watch import read,summaries
T=Path('out/transfer')
def current():
    tests=summaries(T)
    fits={p.parent.name:read(p) for p in (T/'models').glob('*/progress.json')}
    full=next(Path('out/joint-drive/results').glob('full-0-84413'),None)
    logs=Path('out/joint-drive/logs/full-84413-0.log')
    ticks=re.findall(r'^run (\d+)$',logs.read_text(errors='replace'),re.M) if logs.exists() else []
    done=read(full/'summary.json') if full and (full/'summary.json').exists() else {}
    points={}
    if full:
        events=next(full.rglob('episode_000000/events.jsonl'),None)
        if events:
            with events.open() as f:
                for s in f:
                    if 'score_point' not in s:continue
                    try:r=json.loads(s)
                    except ValueError:continue
                    if r.get('type')=='score_point':points[r['point']]=r['sim_time_s']
    return dict(full=dict(ticks=done.get('sim_steps',int(ticks[-1]) if ticks else 0),complete=done.get('complete',False),score=done.get('score'),events=points),fits=fits,trials=tests)
def html(d):
    f=d['full']
    status=f"Completed · {f['score']}/13" if f['complete'] else f"Latest log · {f['ticks']:,} of 45,000 ticks · {len(f['events'])} scoring events so far"
    text=f"""<section><h2>Selected opener · full benchmark</h2><p>{status}</p>
    <p>The 3,000-update projection checkpoint trained with extra driving supervision held the lid open in the qualifying preview and two of four repeat previews. None of those five previews commanded the right gripper closed. These were short autonomous runs on the same local simulator configuration.</p>
    <video controls muted preload="metadata" src="GalBot-opener.mp4"></video>
    <small>Three stable openings and one miss. The panels start at different times to show the opening events together.</small></section>
    <section><h2>Continued training · 802 episodes</h2>
    <p>Each pair starts from the selected opener and sees the same training windows in the same order. The contact variant adds a penalty for right-gripper errors around the first sustained close. The other setting keeps the existing loss. All 49 development episodes and 49 reserved tests stay out of the training batches.</p>
    <table><tr><th>Loss</th><th>Seed</th><th>Episodes processed</th><th>Windows</th><th>Updates</th></tr>"""
    for i in range(4):
        r=d['fits'].get(str(i),{})
        text+=f"""<tr><td>{'Extra contact' if i%2 else 'Original'}</td><td>{[81,109][i//2]}</td><td>{r.get('episodes',0)}/802</td><td>{r.get('windows',0):,}</td><td>{r.get('step',0):,}</td></tr>"""
    text+='</table><p>Training counts refresh at the end of each of 16 groups of episodes.</p><table><tr><th>Policy</th><th>Start</th><th>Valid</th><th>Stable lid</th><th>Right close ticks</th><th>1 cm after close</th></tr>'
    for r in d['trials']:
        start='Reset' if r['assisted_demo'] is None else 'Recorded · '+str(r['assisted_demo'])
        policy='Opener' if r['model']==-1 else ('Contact' if r['model']%2 else 'Original')+' · '+str([81,109][r['model']//2])
        stable='1b_lid_stable_open' in r['scores']
        text+=f"""<tr><td>{policy}</td><td>{start}</td><td>{r['valid']}</td><td>{stable}</td><td>{r['close_ticks']}</td><td>{r['before_lift']>=4 and r['valid']}</td></tr>"""
    return text+'</table><p>Recorded starts test pickup after an assisted approach. A stable lid at those starts comes from the recorded commands. A height event alone cannot confirm controlled extraction.</p></section>'

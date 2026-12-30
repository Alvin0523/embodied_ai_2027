"""Motion-weighted experiment results, read-only."""
from pathlib import Path
import json
D=Path('out/joint-drive')
def detail():
    if not (D/'status.json').exists():return ''
    d=json.loads((D/'status.json').read_text())
    rows=sorted(d['results'],key=lambda r:(['test','overlap','repeat','full'].index(r['stage']),r['k']))
    s=f"""<section><h2>Motion-weighted GR00T recheck</h2><p>{d['note']}. Saved {d['models']}/8 checkpoints. Logged {len(rows)} simulator results.</p>
    <p>Previously, 4/4 runs at 3,000 updates lifted the lid but 0/4 held it open. Mean early base speeds were 0.089 m/s and 0.054 m/s across the two pairs, compared with a development median of 0.266 m/s. This recheck increases the training penalty for base and braking errors, especially while moving. Each run verifies its sample order against the earlier fit.</p>
    <table><tr><th>Stage</th><th>Variant</th><th>Seed</th><th>Updates</th><th>Overlap</th><th>Speed 0–7 s</th><th>Wrist jump</th><th>Initial lift</th><th>Stable lid</th><th>Limit ticks</th><th>Full score</th></tr>"""
    for r in rows:
        def point(key):return 'Yes' if key in r['scores'] else '—'
        m=r['metrics']
        s+=f"""<tr><td>{r['stage']}</td><td>{r['mode']}</td><td>{r['seed']}</td><td>{r['step']}</td><td>{'Yes' if r['smooth'] else 'No'}</td><td>{m.get('speed_first_7',0):.3f} m/s</td><td>{m.get('boundary_p50_mm',0):.1f} mm</td><td>{point('1a_lid_lifted_1cm')}</td><td>{point('1b_lid_stable_open')}</td><td>{r['limited']}</td><td>{str(r['score'])+'/13' if r['complete'] else 'Preview'}</td></tr>"""
    return s+"""</table><p>When a candidate opens stably without clipping, test four further resets. A full episode requires at least two additional clean openings and no clipped reset. If all candidates fail, compare temporal ensembling only when an unusually large jump appears at chunk boundaries. Keep the incumbent pending review.</p>
    <a href="GalBot-drive.json">Drive results</a> · <a href="GalBot-continuation.md">Local supervision notes</a></section>"""

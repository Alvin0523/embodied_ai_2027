"""Local report fragments. All results consumed here are post-run diagnostics."""
from pathlib import Path
import json
J=Path('out/joint-pilot')

def details(out):
    body='''<section><h2>Does more data improve pickup?</h2><video controls muted preload="metadata" src="GalBot-extraction-802.mp4"></video>
    <p>Same assisted start 68, now using the 802-episode pickup fits. Three of four runs crossed 1 cm. The top-right model visibly carried the part over the table. A height event can occur without controlled transfer. This short clip cannot establish successful packing.</p>
    <p>Across three valid setups and two training seeds per model, 3 of 12 larger-data trials and 5 of 12 pilot trials reached 1 cm after at least four close commands. The larger fits also trained for more updates, so this comparison cannot isolate the effect of dataset size. The recorded approach is shared across variants.</p></section>'''
    motion=J/'motion.json'
    if motion.exists():
        body+='<section><h2>Autonomous motion compared with demonstrations</h2><table><tr><th>Group</th><th>n</th><th>Speed, 0–7 s</th><th>Moving, 7–11 s</th><th>Wrist step</th><th>Across chunks</th><th>Within chunks</th></tr>'
        for key,g in json.loads(motion.read_text()).items():
            title=key.replace('projection-','Projections · ').replace('lastblock-','Final block · ').capitalize()
            body+=f"""<tr><td>{title}</td><td>{g['n']}</td><td>{g['speed_first_7']:.3f} m/s</td><td>{100*g['moving_7_to_11']:.1f}%</td><td>{g['wrist_p50_mm']:.1f} mm</td><td>{g['boundary_p50_mm']:.1f} mm</td><td>{g['within_p50_mm']:.1f} mm</td></tr>"""
        body+='</table><p>Medians of per-episode command metrics. Moving means commanded translation above 0.02 m/s. Wrist step measures the change in consecutive right wrist targets in the first 11 seconds. Chunks execute four commands. Incumbent results come from six prior previews.</p><a href="GalBot-motion.csv">Individual traces and commands summary</a></section>'
    probes=[json.loads(p.read_text()) for p in sorted((J/'probes').glob('*.json'))]
    if probes:
        body+='<section><h2>Does the model use the image?</h2><table><tr><th>Model</th><th>Training seed</th><th>Updates</th><th>Approach speed error, original → swapped</th><th>Wrist error near close, original → swapped</th></tr>'
        for p in probes:
            a,b=(p[key]['equal_batch'] for key in ('approach','grasp'))
            body+=f"""<tr><td>{p['mode']}</td><td>{p['seed']}</td><td>{p['step']}</td><td>{a['xy']:.3f} → {a['swapped_xy']:.3f} m/s</td><td>{b['wrist_mm']:.1f} → {b['swapped_mm']:.1f} mm</td></tr>"""
        body+='</table><p>The camera input comes from another development episode in the same source batch and at a similar point in the approach or grasp. Robot state and commands used as context stay fixed. Each source batch has equal weight. An increase in error suggests useful visual information. This test cannot identify which object the policy is using.</p></section>'
    if (out/'GalBot-native-1000.mp4').is_file():
        body+='<section><h2>First autonomous comparison · 1,000 updates</h2><video controls muted preload="metadata" src="GalBot-native-1000.mp4"></video></section>'
    if (out/'GalBot-native-3000.mp4').is_file():
        body+='<section><h2>Autonomous comparison · 3,000 updates</h2><video controls muted preload="metadata" src="GalBot-native-3000.mp4"></video><p>First 12 seconds of four autonomous runs. Left panels tune the projections. Right panels also tune the last transformer block.</p></section>'
    body+='<section><h2>Can the frozen camera features predict motion?</h2><table><tr><th>Training episodes</th><th>Input</th><th>Base error on approach</th><th>Wrist error near close</th><th>Close error near contact</th></tr>'
    for n in (96,802):
        file=out/f'GalBot-vision-readout-{n}.json'
        if not file.exists():continue
        d=json.loads(file.read_text())
        for key,label in [('state','State and command history'),('irrelevant','+ misaligned images'),('aligned','+ aligned images')]:
            a,b=d['approach'][key],d['grasp'][key]
            body+=f"""<tr><td><a href="{file.name}">{n}</a></td><td>{label}</td><td>{a['base_xy']:.3f} m/s</td><td>{b['right_mm']:.1f} mm</td><td>{100*b['close_error']:.1f}%</td></tr>"""
    body+='</table><p>Separate linear models predict the next four commands averaged together. The base metric measures translational velocity error. The wrist metric measures displacement from the current pose. These use a different target and model from the GR00T evaluations. Each of the four development batches has equal weight. The 802-episode diagnostic runs after the feature cache finishes.</p></section>'
    return body

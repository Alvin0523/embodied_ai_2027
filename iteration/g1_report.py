"""Materialize a compact local results ledger from verified trials. Read-only apart from the requested report."""
from pathlib import Path
import csv, json, re, os, sys
from generalist_report import O, collect, save_file
from g1_summary import collect as read_panel, describe

R=Path('out/recheck')
G=R/'g1'
def read(p):
    return json.loads(p.read_text())

def report():
    status=collect()
    lines=['# GalBot · native GR00T progress','',
           f"**{status['stamp']}** · {status['busy']} of 10 account GPUs in use",'',
           '[Experiment design](GalBot-G1-plan.md) · [Decision log](../log.md) · [Full worker report](GalBot-team-status.md) · [Updated plan](GalBot-Claude-plan-local.md)','',
           'Hybrid experiments have a separate table in the full worker report. Each scored trial here starts at reset. GR00T supplies every command using the camera images, joint positions and one instruction. The independent reference policy also consumes its own action and tool history. Simulation scores are separate from offline prediction accuracy. A 1,700-tick preview covers 34 seconds. A full unsuccessful episode lasts 45,000 ticks.','',
           '## Training','',
           '| Job | Run | State | Optimizer steps | Latest saved | Normalization |','|---|---|---|---:|---:|---|']
    statuses={row['label']:row for row in status['rows']}
    for d in sorted((G/'runs').glob('*')):
        if not (d/'job.id').exists():continue
        j=(d/'job.id').read_text().strip()
        s=statuses[j]
        spec=read(d/'train.json')
        latest=max([0]+[int(p.parent.name.split('-')[-1]) for p in (d/'model'/d.name).glob('checkpoint-*/trainer_state.json') if (p.parent/'processor_config.json').is_file()])
        norm='full range' if spec.get('recipe') in ('mix','full-range','d6') else '1st–99th percentile'
        counts=f"{max(s['step'],latest):,} / {spec['steps']:,}" if s['state']!='retired' else f"{latest:,} saved"
        lines.append(f"| [{j}]({d.resolve()}/{j}.log) | {d.name} | {s['state']} | {counts} | {latest:,} | {norm} |")
    lines+=['','G1A was stopped after its first saved checkpoint. The stock 20,000-update schedule would visit 654 of the 802 demonstrations. G1B changes the fraction per episode split to 0.02. The row-index audit projects all 802 by update 15,303 if uninterrupted. D6 uses the same schedule with continuous rotation columns and full-range normalization. It changes both factors.','',
            '## Simulator evidence','',
            'Lift is the first 1 cm rise of the lid. Open means the official stable-opening event. Part is a 1 cm rise of the old part and does not establish that the gripper held it. Pack is the official placement credit. Early counts right-gripper closure before stable opening.','',
            '| Trial | Window sent | Verified starts | Completed episodes | Lift | Open | Part | Pack | Early | Mean / 13 | Best / 13 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    root=R/'night-generalist-v23-dev20'
    panels=[root]+sorted((G/'eval').glob('*'))
    incomplete=[]
    for p in panels:
        if not (p/'job.id').exists():continue
        jid=(p/'job.id').read_text().strip()
        if p!=root and read(p/'plan.json')['mode'] in ('exercise','diagnostic','quick'):continue
        data=read_panel(p)
        stats=describe(data).get('all')
        if any(x['status']=='unfinished' for x in data):
            incomplete.append(f"{p.name} ({sum(x['status']=='unfinished' for x in data)} pending or missing)")
        if not stats:continue
        valid=[x for x in data if 'score' in x]
        a,b,c,d=[stats['events'].get(name,0) for name in ['1a_lid_lifted_1cm','1b_lid_stable_open','2_part_lifted_1cm','3_part_in_box_stable']]
        name=p.name if p!=root else 'Euler-1 reference'
        lines.append(f"| [{name}]({p.resolve()}) | {valid[0]['replan']} | {len(valid)}/{len(data)} | {stats['complete']} | {a} | {b} | {c} | {d} | {stats['early_right']} | {stats['mean_points']:.2f} | {max(r['score'] for r in valid)} |")
    if incomplete:
        lines+=['','Pending or incomplete groups are shown separately. Means for them cover only verified starts.','',*['- '+x for x in incomplete]]
    lines+=['','The two three-point reference previews were uncontrolled disturbances. The part stayed inside the chamber in [3869](GalBot-3869-disc-tip.mp4) and [9666](GalBot-9666-disc-tip.mp4). Neither hand was commanded closed. Failed startup attempts are retained as infrastructure failures.','',
            '## Held-out demonstration diagnostics','',
            'The first-four wrist and base errors average the individual episode means over 49 development demonstrations. The event column is the count of grip transitions detected within two 50 Hz ticks at a lead of eight ticks. Smoothness, classification and loss do not earn any simulator points.','',
            '| Checkpoint | Windows | Left mm | Right mm | Right angle ° | Base mm/s | Grip timing |','|---|---:|---:|---:|---:|---:|---:|']
    for f in sorted((R/'g1-dev/scores').glob('*/summary.json')):
        res=read(f)
        assert res['split']=='dev' and res['evaluation_only']
        m=res['metrics'];x=m['equal_episode_mean']
        e=next(x for x in m['grip_onsets'] if x['group']=='all' and x['lead']==8)
        lines.append(f"| [{f.parent.name}]({f.resolve()}) | {m['windows']:,} | {x['left_xyz_mm_first4']:.1f} | {x['right_xyz_mm_first4']:.1f} | {x['right_geodesic_deg_first4']:.1f} | {x['xy_mm_s_first4']:.1f} | {round(e['events']*e['within2'])}/{e['events']} |")
    lines+=['','## Selected clips','']
    for f in sorted(O.glob('GalBot-two-starts-*.json'),key=lambda x:x.stat().st_mtime,reverse=True):
        j=read(f)
        if 'model_summary' not in j or not f.with_suffix('.mp4').is_file():continue
        r=j['model_summary']
        if not all(x['controller']=='model-only' and not x['assisted'] for x in r):continue
        if '/g1/eval/' not in j['experiment'] and 'night-generalist-v23-dev20' not in j['experiment']:continue
        lines.append(f"- [{r[0]['variant']} · {r[0]['scene']} and {r[1]['scene']} · {r[0]['prefix']} commands per query]({f.with_suffix('.mp4').name})")
    lines+=['','## Scope','',
            'Checkout, logs, data, weights, recordings and packaging artifacts stay local. The 20 development starts cover two nominal, six single-axis, eight corner and four extra starts. A distinct random sample of 20 is sealed for the frozen candidate.']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    body=report()
    if sys.argv[1:]==['--save']:save_file(O/'GalBot-G1-results.md',body)
    print(body,end='')

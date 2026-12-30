"""One row per finalized autonomous screen. Reject missing results."""
from ground_monitor import *
import csv,numpy as np
out=status_file.with_name('GalBot-trials.csv')
rows=[]
for f in sorted(R.glob('eval/*/trial-*/diagnostics.json')):
    cfg=read(f.parent.parent/'config.json')
    if cfg['steps']!=1500:continue
    d=read(f)
    tr=np.load(f.with_name('trace.npy'))
    gt=read(f.with_name('gate.json'))
    pts=d['points']
    times={e['point']:e['sim_time_s'] for e in map(json.loads,next(f.parent.rglob('events.jsonl')).open()) if e.get('type')=='score_point'}
    reach=np.flatnonzero(tr[:,0]>=2)
    rows.append(dict(controller=cfg['kind'],model_seed=cfg['seed'],trial=f.parent.name,sim_seconds=d['steps']/50,
        full_episode=d['complete'],lid_1cm_s=times.get('1a_lid_lifted_1cm'),stable_lid_s=times.get('1b_lid_stable_open'),
        part_lift_s=times.get('2_part_lifted_1cm'),right_close_command_seconds=d['close_ticks']/50,
        base_mean_command_mps_first_7s=round(d['speed'],4),phase_probe_reach_or_later_s=round(reach[0]*.08,2) if len(reach) else None,
        camera_probe_open_s=gt['trigger']))
assert len(rows)==18
with out.open('w') as dest:
    w=csv.DictWriter(dest,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for k in labels:
    x=[r for r in rows if r['controller']==k]
    print(k,'lift, stable, part, close, reach-or-later, gate', [sum(r[key] is not None and r[key]>0 for r in x) for key in ('lid_1cm_s','stable_lid_s','part_lift_s','right_close_command_seconds','phase_probe_reach_or_later_s','camera_probe_open_s')])

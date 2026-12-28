from pathlib import Path
import json
from generalist_odopublic_train_data import table,digest,PATH
from generalist_trajectory_data import load
R=Path('out/recheck')
src=R/'night-generalist-measured/plan.json'
p=R/'night-generalist-public'
p.mkdir(exist_ok=True)
assert not (p/'job.id').exists()
meas=json.loads(src.read_text())
records=table()
stats=load(PATH/'stats.pt')
assert len(records)==802 and stats['n']==366173
assert sum(r['starts'] for r in records.values())==366173
scripts=['generalist_odopublic_codec','generalist_odopublic_train_data','generalist_public',
         'generalist_public_train','night_generalist_public_fit']
extra=[Path('iteration')/(i+'.py') for i in scripts]+[PATH/'stats.pt',PATH/'index.json',src]
rows=[]
for base in [meas[0],meas[2]]:
    assert not base['prior_pos'] and not base['prior_rot'] and base['frame']=='base'
    for active in (True,False):
        group='world' if active else 'local'
        s=dict(base,name=f"public-{group}-{base['seed']}",sensor_windows=366173,use_world=active,
               files={**base['files'],**{str(k):digest(k) for k in extra}})
        rows.append(s)
q=p/'plan.json'
if q.exists():assert json.loads(q.read_text())==rows
else:q.write_text(json.dumps(rows,indent=2)+'\n')
print([(r['name'],r['sensor_windows'],r['expected_draw'][:8])for r in rows])

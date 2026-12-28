from pathlib import Path
import json
from generalist_route_train import training_routes
from generalist_data import manifest
from generalist_odopublic_train_data import table,digest,PATH
from generalist_trajectory_data import load
R=Path('out/recheck')
src=R/'night-generalist-measured/plan.json'
p=R/'night-generalist-route'
p.mkdir(exist_ok=True)
assert not (p/'job.id').exists()
meas=json.loads(src.read_text())
records=table()
stats=load(PATH/'stats.pt')
assert len(records)==802 and stats['n']==366173
assert sum(r['starts'] for r in records.values())==366173
scripts=['generalist_odopublic_codec','generalist_odopublic_train_data','generalist_route',
         'generalist_route_train','night_generalist_route_fit']
extra=[Path('iteration')/(i+'.py') for i in scripts]+[PATH/'stats.pt',PATH/'index.json',src]
extra+=[Path('out/recheck/generalist-render/plans-v19/labels.npz'),Path('out/recheck/generalist-audit/opening-modes-train-v18.npz')]
train=[r for r in manifest() if r['split']=='train']
rows=[]
for base in [meas[0],meas[2]]:
    assert not base['prior_pos'] and not base['prior_rot'] and base['frame']=='base'
    for group in ['joint','cluster','single']:
        labels,probs=training_routes(group,train)
        s=dict(base,name=f"route-{group}-{base['seed']}",sensor_windows=366173,use_world=True,
               route_type=group,learned_prior=probs,
               files={**base['files'],**{str(k):digest(k) for k in extra}})
        rows.append(s)
q=p/'plan.json'
if q.exists():assert json.loads(q.read_text())==rows
else:q.write_text(json.dumps(rows,indent=2)+'\n')
print([(r['name'],r['sensor_windows'],r['expected_draw'][:8])for r in rows])

"""Freeze a named panel of complete, verified model artifacts. No Slurm calls."""
import json,hashlib,sys,random
from pathlib import Path
R=Path('out/recheck')
def read(p):return json.loads(p.read_text())
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as p:
        for x in iter(lambda:p.read(1048576),b''):h.update(x)
    return h.hexdigest()
def panel(name,checkpoints,scenes,prefix=4,steps=1800,seed=611):
    assert name.startswith('night-generalist-') and len(scenes)==len(set(scenes))
    root=R/name
    root.mkdir(exist_ok=True)
    assert not (root/'job.id').exists()
    choices=[]
    for f in checkpoints:
        f=Path(f)
        item=read(f.with_suffix('.json'))
        spec=read(f.parents[2]/'plan.json')[int(f.parent.name)]
        assert item['episodes']==802 and item['name']==spec['name']
        files=dict(spec['files'])
        for p in ['iteration/night_generalist_ref.py','iteration/benchmark.py','iteration/generalist_model.py','iteration/night_generalist_eval.py','eval_galbot.py']:
            if p in files:assert sha(p)==files[p]
            files[p]=sha(p)
        choices.append(dict(variant=spec['name'],base='pilot/batch-1798098725/checkpoints/001000/pretrained_model',
                    checkpoint=str(f),sha256=sha(f),files=files,steps=steps,rate=50,prefix=prefix))
    rng=random.Random(seed)
    rows=[dict(s,scene=scene,rng=seed+j) for j,scene in enumerate(scenes) for s in rng.sample(choices,len(choices))]
    assert len(rows)<=64 and rows and all(0<=r['scene']<=10000 for r in rows)
    p=root/'plan.json'
    if p.exists():assert read(p)==rows
    else:p.write_text(json.dumps(rows,indent=2))
    print(name,len(rows),[s['variant'] for s in choices],flush=True)
if __name__=='__main__':
    name=sys.argv[1]
    panel(name,[R/f'night-generalist-fit/94515/{int(i)}/epoch-1-shard-12.pt' for i in sys.argv[2:]], [6361,5523])


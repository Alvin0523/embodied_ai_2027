"""Keep GalBot experiment tags local while Slurm displays exactly htx."""
from pathlib import Path
import json
from confirm_watch import atomic

MAP=Path('out/recheck/dock/htx-job-map.json')

def load():
    return json.loads(MAP.read_text()) if MAP.is_file() else {}

def logical(rows):
    tags=load()
    return [(r[0],tags.get(r[0].split('_')[0],r[1]) if r[1]=='htx' else r[1],*r[2:]) for r in rows]

def record(job,tag):
    # Caller holds the same submission lock as the four GalBot launchers.
    assert str(job).isdigit() and tag
    tags=load()
    tags[str(job)]=tag
    MAP.parent.mkdir(parents=True,exist_ok=True)
    atomic(MAP,json.dumps(tags,indent=2,sort_keys=True))

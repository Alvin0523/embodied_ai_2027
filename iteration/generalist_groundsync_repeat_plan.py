from pathlib import Path
from hashlib import sha256
import json
R=Path('out/recheck')
s=R/'night-generalist-groundsync'
p=R/'night-generalist-groundsync-repeat'
p.mkdir(exist_ok=True)
assert not (p/'job.id').exists()
x=json.loads((s/'plan.json').read_text())[0]
assert x['name']=='groundsync-split-2519' and x['seed']==2519
k='iteration/night_generalist_groundsync_retry.py'
x['files'][k]=sha256(Path(k).read_bytes()).hexdigest()
(p/'plan.json').write_text(json.dumps([x],indent=2))
print(x['name'],x['examples'])

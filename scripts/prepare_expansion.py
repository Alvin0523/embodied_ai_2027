"""Stage additional demonstrations without altering the running training set."""
import json
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
from pilot_data import REPO,candidates,validate
import pandas as pd
import numpy as np
import av
rev=Path('pilot/revision').read_text().strip()
files=HfApi().list_repo_files(REPO,revision=rev,repo_type='dataset')
roots=sorted(r for r in candidates(files) if '/batch1/' in r)[:64]
assert len(roots)==64 and roots[:16]==Path('pilot/selection').read_text().splitlines()
base=Path('pilot/data').resolve()
snapshot_download(repo_id=REPO,revision=rev,repo_type='dataset',local_dir=base,allow_patterns=[r+'/*' for r in roots[16:]],max_workers=5)
rows=[]
for i,r in enumerate(roots):
    p=base/r
    validate(p)
    df=pd.read_parquet(next((p/'data').rglob('*.parquet')))
    a=np.stack(df.action)
    x=np.stack(df['observation.state'])
    assert np.isfinite(a).all() and np.isfinite(x).all()
    assert np.allclose(df.timestamp,np.arange(len(df))/30,atol=.0001)
    for cam in (p/'videos').iterdir():
        with av.open(str(next(cam.rglob('*.mp4')))) as v:
            assert v.streams.video[0].frames in (0,len(df)), (r,cam,len(df))
    edges=np.where(np.diff(a[:,15]<0))[0]+1
    rows.append(dict(episode=i,path=r,split='train' if i<48 else 'dev' if i<56 else 'test',frames=len(df),right_transitions=edges.tolist(),frozen_fraction=float((abs(np.diff(x,axis=0)).max(1)==0).mean())))
    Path('pilot/expanded-audit.tmp').write_text(json.dumps(rows,indent=2))
    print('validated',i,len(df),len(edges))
Path('pilot/expanded-audit.tmp').replace('pilot/expanded-audit.json')
print('Total',len(rows),sum(r['frames'] for r in rows))

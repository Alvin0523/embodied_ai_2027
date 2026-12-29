"""Fit the early last-wall displacement from geometry-matched training episodes."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from confirm_watch import atomic
SOURCE='9836bd53330b5af4e60d3e06a7a7999988e7f470f83ec3d7892a20e8d84c61e7'
DEST=Path('out/recheck/field/contact-down-train-v1.json')

def fit(file):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==SOURCE
    with file.open()as f:rows=list(csv.DictReader(f))
    n=len(rows)
    assert len(set(r['episode_id']for r in rows))==n==18
    for row in rows:
        p=Path('out/recheck/generalist-train-original')/row['episode_id']
        src=json.loads((p/'source.json').read_text())
        assert src['episode']==int(row['episode_id'])and src['split']=='train'
        assert src['revision']=='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
        assert int(row['raw_obs_end'])-int(row['raw_obs_t'])==24
        assert float(row['entry_tip_x_mm'])<0.
    z=np.asarray([[r['tip_dz24_mm'],r['sponge_dz24_mm']]for r in rows],float)
    both=int(np.all(z<0,axis=1).sum())
    assert np.isfinite(z).all() and both==16
    median=np.median(z,axis=0)
    # Conservatively shrink both displacements for the first controlled test.
    amount=min(.004,.0004*float(min(-median)))
    assert .003<amount<.004
    return dict(split='train',episodes=n,downward=both,median_mm=median.tolist(),
                ticks=24,down_m=amount,sha256=SOURCE)
if __name__=='__main__':
    result=fit(Path(sys.argv[1]))
    if DEST.exists():assert json.loads(DEST.read_text())==result
    else:atomic(DEST,json.dumps(result,sort_keys=True,indent=2))
    print(result)

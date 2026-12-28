"""Resolve train-only public pose features at the exact policy query.
Features are derived only from public joints and the two end-effector sensors.
"""
from functools import lru_cache
from pathlib import Path
import torch,hashlib,json
from generalist_trajectory_data import load
from generalist_data import LAGS
PATH=Path('out/recheck/generalist-render/public-v18')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(maxsize=1)
def table():
    f=PATH/'index.json'
    assert digest(f)=='52ea0152e4eb39013ea6fb4684d3cd0559c571b525e26ca1df60db71dfcb3d62'
    meta=json.loads(f.read_text())
    assert meta['queries']==366173 and meta['episodes']==802 and meta['split']=='train'
    assert tuple(meta['lags'])==LAGS and digest(PATH/'stats.pt')==meta['stat']
    assert digest(Path('iteration/generalist_odopublic_codec.py'))==meta['codec']
    return {r['episode']:r for r in meta['records']}

def attach_world(ds,rows):
    ep=ds['episode'].cpu();ticks=ds['ix'].cpu()
    x=torch.zeros(len(ep),50);valid=torch.zeros(len(ep),dtype=torch.bool)
    for row in rows:
        assert row['split']=='train'
        i=int(row['episode'])
        if i not in table():continue
        r=table()[i]
        f=PATH/'train'/f'{i:03}.pt'
        assert digest(f)==r['sha256']
        z=load(f)
        assert z['split']==r['split']==row['split'] and z['episode']==i
        assert z['action_hash']==r['action_hash']==row['action_hash']
        order,=torch.where(ep==i)
        assert len(order)==r['starts']
        j=torch.searchsorted(z['ix'],ticks[order])
        assert torch.equal(z['ix'][j],ticks[order])
        x[order]=z['features'][j];valid[order]=True
    assert torch.isfinite(x).all()
    ds['odometry']=x.to(ds['ix'].device)
    ds['has_odo']=valid.to(ds['ix'].device)
    return int(valid.sum())

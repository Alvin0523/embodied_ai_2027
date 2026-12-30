"""Extract the final left-hand press from open-to-shut demonstration windows.

Train only. This fits one robust relative trajectory from many weak examples.
No simulator measurements, task events, or evaluation rollouts enter the fit.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from ground_data import load, record, velocity
from geometry import fk

D = Path('out/recheck/intent-close')
K = np.array([-45,-32,-24,-16,-8,0,12,24,36])


def extract(item):
    ep,images = item
    assert record(ep)['split']=='train'
    _,a,q = load(ep)
    a,q = a[-200:],q[-200:]
    wrists = fk(torch.tensor(q))[:,0].numpy()
    tip = wrists[:,:,:3,3]-.21*wrists[:,:,:3,0]
    z = tip[:,0,2]
    i = int(np.argmin(z[52:136])+52)
    path = tip[i+K]
    # The final press must be a distinct downward approach followed by a
    # withdrawal. Favor open, stationary-base examples with the other arm clear.
    transition = float(np.abs(images[3].astype(float)-images[5]).mean())
    still = float(np.abs(images[5].astype(float)-images[6]).mean())
    if not ((a[i-32:i+25,14:16]>0).all() and np.isfinite(path).all() and
            z[i-32]-z[i]>.10 and z[i+36]-z[i]>.085 and .90<z[i]<1.32
            and path[1:6,1,2].min()>z[i]+.12 and
            np.linalg.norm(velocity(a[i-24:i+12]),axis=-1).mean()<.14
            and transition>8 and still<transition):
        return
    delta=path[1,0]-path[5,0]
    return dict(ep=ep,offset=i-200,transition=transition,still=still,
                delta=delta.tolist(),path=path[:,0].tolist())


def collect():
    torch.set_num_threads(1)
    D.mkdir(exist_ok=True)
    items=[]
    for p in sorted(Path('out/recheck/lid').glob('??.npz')):
        with np.load(p) as z:
            items.extend((int(ep),im) for ep,im,d in zip(z['episode'],z['im'],z['dev']) if not d)
    assert len(items)==len(set(k for k,_ in items))==686
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=[r for r in pool.map(extract,items) if r]
    print(len(records),'left hand terminal press candidates')
    (D/'examples.json').write_text(json.dumps(records))
    return records


def fit(rows):
    # In the side-on demonstrations -y carries the hand across the top, and
    # fingertip x varies little. Retain this coherent family of open-hand sweeps.
    use=[r for r in rows if r['delta'][1]>.06 and abs(r['delta'][0])<.10]
    assert len(use)>30
    paths=np.array([r['path'] for r in use])
    rel=paths-paths[:,5:6]
    relative=np.median(rel,0)
    contact=np.median(paths[:,5],0)
    assert relative[0,1]>.08 and relative[0,2]>.15 and 1.08<contact[2]<1.28
    data=dict(train_examined=686,terminal_candidates=len(rows),used=len(use),
              episodes=[r['ep'] for r in use],relative=relative.tolist(),contact=contact.tolist(),
              offsets=K.tolist(),delta_percentiles=np.percentile(rel[:,1],[10,50,90],0).tolist(),
              open_hand=True,source='Training FK wrists and head frame changes, weak press labels')
    (D/'intent.json').write_text(json.dumps(data,indent=2))
    print(json.dumps({k:v for k,v in data.items() if k not in ('episodes','relative')}))


if __name__=='__main__':
    import sys
    fit(json.loads((D/'examples.json').read_text()) if sys.argv[1:]==['--reuse'] else collect())

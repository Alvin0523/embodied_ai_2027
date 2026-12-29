"""CPU-only checks of the assisted contact experiment and its comparison unit."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from feedback_dense_select import order,perturb,ramp


def check_actions():
    spec=dict(cut=20,entry=100,stop=180)
    rng=np.random.default_rng(101)
    x=rng.uniform(-1.5,1.5,size=(160,20)).astype('f')
    before=x.copy()
    a=perturb(x,spec,'nominal')
    b=perturb(x,spec,'lower')
    assert np.array_equal(x,before) and np.array_equal(x,a)
    assert not np.delete(a-b,9,axis=1).any()
    assert not (a-b)[:65].any() and not (a-b)[-1].any()
    assert np.allclose((a-b)[80:144,9],.006,atol=3e-7)
    assert ramp(84,100)==ramp(179,100)==0.
    assert ramp(100,100)==ramp(163,100)==1.
    assert order(355,0)==order(355,1)[::-1]
    assert len(set(order(355,0)))==2


def audit(folder):
    spec=json.loads((folder/'trial.json').read_text())
    assert spec['category']=='assisted_dense_train' and spec['split']=='train'
    assert len(spec['cases'])==len(set(r['sha256']for r in spec['cases']))==16
    assert all(r['episode']!=103 for r in spec['cases'])
    assert sum(r['yaw']>.8 for r in spec['cases'])==8
    assert all(r['drive']<.01 and r['span']>=60 for r in spec['cases'])
    digest=lambda p:hashlib.sha256((folder/p).read_bytes()).hexdigest()
    assert digest('check.py')==(folder/'check.sha').read_text().strip()
    assert all(digest(p) in (folder/'check.py').read_text()for p in
               ('trial.json','feedback_expert_parity.py','feedback_dense_select.py'))
    assert digest('feedback_physics_parity.py')in(folder/'feedback_expert_parity.py').read_text()
    data=json.loads((folder/'evidence.json').read_text())
    assert data['completed'] and data['source']==spec and len(data['rows'])==64
    design=[(r['episode'],k,arm) for r in spec['cases'] for k in (0,1)
            for arm in order(r['episode'],k)]
    assert design==[(r['episode'],r['repeat'],r['arm'])for r in data['rows']]
    for v in data['rows']:
        if v['readback']['strict']:
            assert len(v['trace'])==96 and len(v['contact'])==80
            assert v['longest']==max(map(len,v['contact'].split('0')))
            assert v['hits']==v['contact'].count('1')
            assert v['valid']==(v['approach_grip'] and v['free_hits']==0)
            assert v['success']==(v['valid']and v['grip']and v['longest']>=25)
        else:assert not v['valid'] and not v['success']
    print('Verified 64 training branches, blocked order, readback and all contact streaks')


if __name__=='__main__':
    assert __debug__
    check_actions()
    if len(sys.argv)>1:audit(Path(sys.argv[1]))
    print('Training height checks passed')

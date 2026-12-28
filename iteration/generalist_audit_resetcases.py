"""Match the preregistered reset strata with audited simulation ledgers. Offline only."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from geometry import fk,mat
from generalist_audit import D,read,write,require,LID
from generalist_audit_v2 import digest_file,npz

PLAN_SHA='021465dc728a2f49b640f19d93604a5ac179bb9e88a463a5ac08e28649c33fde'
PLAN_FILE=D/'reset-preregistration.json'

def measured(folder):
    z=npz(folder,'robot')
    assert z['tick'][0]==0 and np.all(z['q'][0]==0)
    q=torch.as_tensor(z['q'][:1])
    hand=fk(q)[0,0].double()
    local=mat(torch.as_tensor(z['r'][0]).double())*torch.tensor([1,-1,-1])
    rot=local@hand[:,:3,:3].transpose(-1,-2)
    xyz=z['p'][0]-(rot@hand[:,:3,3:])[...,0].numpy()
    heading=np.rad2deg(torch.atan2(rot[:,1,0],rot[:,0,0]).numpy())
    return np.c_[xyz[:,:2],heading]

def reconcile():
    require(digest_file(PLAN_FILE)==PLAN_SHA,'the preregistered list changed')
    p=read(PLAN_FILE)
    slots={seed:k for k,seeds in p['diagnostics'].items()for seed in seeds}
    uniform=p['confirmation']
    strata=defaultdict(list)
    confirmation=[]
    standard=[]
    for path in sorted(D.glob('night-generalist-*.json')):
        report=read(path)
        if 'rows' not in report:continue
        for r in report['rows']:
            seed=r['scene']
            require(r['source_reviewed'],'unverified ledger')
            f=Path(r['folder'])
            obs=measured(f)
            item=dict(scene=seed,variant=r['variant'],job=report['job'],index=r['index'],folder=str(f),
                completed=r['complete'],n=r['steps'],events=r['events'],stable=LID in r['events'],
                premature=r['outcome']['premature'],sha=r['ledger'].get('checkpoint',{}).get('sha256'))
            if seed in uniform:
                confirmation.append(item)
                continue
            if seed in slots:
                expected=np.array(p['diagnostic_geometry'][str(seed)]['pose_m_deg'])
                group=slots[seed]
            elif seed in (6361,5523):
                source=read(Path('out/recheck/generalist-codec/domain-scene.json'))['per_seed'][str(seed)]
                expected=np.array(source['expected_seeded_root_xy_yaw_deg'])
                group='existing'
            else:continue
            residual=np.abs(obs-expected[None]).max(axis=0)
            require(np.all(residual<[2.e-6,2.e-6,2.e-4]),'measured base inconsistent with planned seed '+str(f))
            if group=='existing':
                standard.append(residual.tolist())
                continue
            item.update(observed_xy_m_deg=obs.mean(0).tolist(),max_error_xy_m_deg=residual.tolist())
            strata[group].append(item)
    counts={g:len(strata[g])for g in p['diagnostics']}
    control=np.asarray(standard)
    result=dict(signature=PLAN_SHA,n_reference=len(standard),reference_residual=control.max(0).tolist(),
        diagnostics=dict(strata),evaluated=counts,confirmation_n=len(confirmation))
    write('reset-reconciliation.json',result)
    if confirmation:
        assert len({r['sha'] for r in confirmation})==1 and None not in {r['sha']for r in confirmation}
        assert len({r['scene'] for r in confirmation})==len(confirmation)
        ordered=sorted(confirmation,key=lambda r:uniform.index(r['scene']))
        write('reset-confirmation.json',dict(signature=PLAN_SHA,rows=ordered,
            remaining=[s for s in uniform if s not in {r['scene']for r in ordered}]))
    print('Verified',len(standard),'reference starts',result['reference_residual'],counts,'uniform',len(confirmation))

if __name__=='__main__':
    torch.set_num_threads(1)
    reconcile()

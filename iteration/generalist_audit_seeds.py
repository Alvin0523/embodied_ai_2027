"""Preregister local simulation resets. Offline only. Never imported by training or actors."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np

BASE=Path('out/recheck')
OUT=BASE/'generalist-audit'/'reset-preregistration.json'
SIM=Path('ecm2027_sim_track')
SRC=[SIM/'robofinals_tasks/chamber_service_task.py',SIM/'robofinals/modules/tasks/base.py',
     SIM/'robofinals/core/orchestrate/orchestrate.py',Path('iteration/benchmark.py'),
     Path('iteration/generalist_codec_domain_scene.py'),Path('chamber_server.local.json')]
MID=np.array([.4,-.85,90.])
RANGE=np.array([.1,.1,10.])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def offsets(seed):
    rng=np.random.default_rng(int(seed))
    rng.random(8)  # Two sponge pose draws, one at spawn and another at first reset.
    return rng.uniform(-1.,1.,size=3)

def crosscheck():
    from generalist_codec_domain_scene import rng_audit
    cfg=read(SRC[-1])
    assert cfg['device']=='cpu' and cfg['physics_backend']=='physx' and cfg['num_envs']==1
    assert Path(cfg['layout']).name=='scene04_1.usd'
    samples=read(BASE/'generalist-codec/domain-scene.json')['per_seed']
    n=0
    for seed,r in samples.items():
        pose=MID+RANGE*offsets(int(seed))
        assert np.max(abs(pose-rng_audit(int(seed))[2]))<1e-12
        for tail in ('min','max'):
            error=abs(pose-r['measured_base_xy_yaw_deg'][tail])
            assert np.all(error<[1.e-6,1.e-6,1.e-4])
        n+=r['count']
    assert n>=27
    return n

def prior_scenes():
    paths=list(Path('out/approach-study/confirm').glob('*.json'))
    paths+=list(BASE.glob('*/plan.json'))+list(BASE.glob('evening/*/plan.json'))
    paths.extend([BASE/'conditions.json',BASE/'night-review/bank-sources.json'])
    def visit(record):
        if isinstance(record,list):
            for member in record:yield from visit(member)
        elif isinstance(record,dict):
            for k,v in record.items():
                if k in ('scene','scene_seed','seed') and str(v).isdigit() and 0<=int(v)<=10000:yield int(v)
                elif k not in ('score','scores','outcome','events','success'):yield from visit(v)
    # Configurations only. Never rank or filter by result.
    exclude={42,6361,5523}
    for path in paths:
        if any(t in str(path).lower() for t in ('test','sealed','holdout','withheld')):continue
        exclude.update(visit(read(path)))
    return sorted(exclude)

def groups(exclude):
    pool=np.setdiff1d(np.arange(10001),np.asarray(exclude))
    values=np.stack([offsets(seed) for seed in pool])
    assigned=[]
    def choose(target,num=1):
        order=np.argsort(np.linalg.norm(values-target,axis=1),kind='stable')
        picks=[int(pool[i]) for i in order if int(pool[i]) not in assigned][:num]
        assigned.extend(picks)
        return picks
    groups={'nominal':choose(np.zeros(3),2)}
    for i,name in enumerate(('x','y','yaw')):
        axis=np.eye(3)[i]*.8
        groups[name]=choose(-axis)+choose(axis)
    assert len(set(assigned))==8
    # The fixed stream is independent of scene generation. Never compute, sort,
    # inspect or stratify geometry when drawing these confirmation cases.
    stream=np.random.Generator(np.random.PCG64(2026122814))
    uniform=stream.choice(np.setdiff1d(pool,assigned),size=8,replace=False).tolist()
    assert len(set(assigned+uniform))==16 and not set(exclude).intersection(assigned+uniform)
    geometry={str(seed):dict(delta_mm_deg=np.round(offsets(seed)*[100,100,10],4).tolist(),
                         pose_m_deg=np.round(MID+RANGE*offsets(seed),7).tolist()) for seed in assigned}
    return dict(diagnostics=groups,diagnostic_geometry=geometry,confirmation=uniform)

def main():
    if OUT.exists():
        old=read(OUT)
        assert all(sha(Path(p))==v for p,v in old['sources'].items())
        exclude=old['excluded_ids']
    else:exclude=prior_scenes()
    n=crosscheck()
    data=groups(exclude)
    from generalist_codec_domain_scene import rng_audit
    for seed,geo in data['diagnostic_geometry'].items():
        assert np.max(abs(rng_audit(int(seed))[2]-geo['pose_m_deg']))<1e-7
    if OUT.exists():assert all(old[k]==v for k,v in data.items())
    else:
        record=dict(registered_utc=datetime.now(timezone.utc).isoformat(),sources={str(p):sha(p)for p in SRC},
            source_checker=sha(Path(__file__)),verified_observations=n,numpy=np.__version__,
            population='Integers 0 to 10000 inclusive accepted by the local benchmark. Only a first reset on a new single-environment process.',
            excluded_ids=exclude,exclusion='Previously configured scene or seed values in public planning files. No rollout result used.',
            nominal='Expected task anchor [0.4, -0.85, 90 deg]. Two nearest by Euclidean norm after scaling X, Y and yaw offsets by [0.1 m, 0.1 m, 10 deg].',
            axes='Negative first, then positive. Nearest to +/-0.8 of official half-range on one axis with the other two centered.',
            confirm_draw='PCG64 seed 2026122814, uniform sample of eight distinct remaining IDs in draw order. No geometry matching.',
            rules=['Use only scene IDs as local environment seeds. No geometry or seed as policy or training input.',
               'Diagnostic panel is for development. Reuse identical cases, input cadence, horizon and paired order for each challenger.',
               'Freeze one checkpoint hash and inference settings before opening confirmation. Run all eight in order, without case substitution or early stopping based on outcome.',
               'Separate incomplete previews, failures and full episodes. Report stable opening, early closure, every official event and full episode score when complete. Count every assigned case.',
               'No access to the 49 sealed recordings. These are sampled simulator seeds, not organizer-provided hidden evaluation seeds.'],**data)
        with OUT.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(data,'digest',sha(OUT))
if __name__=='__main__':main()

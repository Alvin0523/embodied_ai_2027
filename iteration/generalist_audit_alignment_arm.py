"""Rebuild the V20 schedule and shifted-vs-original intervention independently on CPU."""
from generalist_audit_public_pair import training as lineage,CLAIMS,digest_file,torch,np,Path,BASE,read,write
from generalist_opening_starts import BANK
from generalist_trajectory_data import load
from functools import lru_cache
from collections import Counter
import hashlib,sys
ROOT=BASE/'night-generalist-alignment-public'
PLAN='0c36002eda535b5e9dececdd0bddeccbea2ba0b89368509e587e6092fa12311e'
def sha(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
@lru_cache(maxsize=1)
def tables():
    record=read(BANK/'index.json')
    assert record['split']=='train' and record['episodes']==802
    keys=['episode','ix','early','keep','near','exact','edge']
    d={k:[]for k in keys}
    for src in record['parts']:
        part=load(Path(src['path']))
        for k in d:d[k].append(part[k].numpy())
    d={k:np.concatenate(v)for k,v in d.items()}
    labels=np.load(BASE/'generalist-audit/opening-modes-train-v18.npz')
    assert np.array_equal(np.unique(d['episode']),labels['episode'])
    mapping={int(e):int(l)for e,l in zip(labels['episode'],labels['mode'])}
    pairs=load(BASE/'generalist-render/warpstudy-v1/pairs.pt')
    ep=pairs['common']['episode'].numpy()
    assert set(ep)<=set(mapping)
    return d,mapping,ep
@lru_cache(maxsize=2)
def schedule(seed):
    d,mode,ep=tables()
    n=1600
    rng=np.random.default_rng(seed+751)
    keep=np.flatnonzero(d['keep'])
    assert len(keep)==12832 and set(Counter(d['episode'][keep]).values())=={16}
    halves=[]
    for j in range(2):
        halves.append(np.r_[rng.permutation(keep),rng.permutation(keep)][:n*12].reshape(n,12))
    order=np.random.default_rng(seed+860).random((n,2,12)).argsort(-1)
    ids=np.stack(halves,axis=1)[np.arange(n)[:,None,None],np.arange(2)[:,None],order].reshape(n,24)
    kept=np.stack([d['episode'][ids],d['ix'][ids]],-1)
    pair=torch.randperm(len(ep),generator=torch.Generator().manual_seed(seed+10187)).numpy()[:8*n].reshape(n,8)
    assert pair.size==12800 and len(np.unique(pair))==12800
    def counts(ep):return np.bincount([mode[int(i)]+1 for i in ep.ravel()],minlength=5).tolist()
    return dict(draw=sha(kept),keep_draw=sha(kept[:,:12]),pair_sha256=sha(pair),opening_examples=int(d['early'][ids].sum()),
      near_examples=int(d['near'][ids].sum()),measured_examples=int(d['exact'][ids].sum()),switches=int(d['edge'][ids].astype(bool).sum()),
      ordinary_episodes=int(len(np.unique(kept[:,:,0]))),ordinary_unique=int(len(np.unique(ids))),paired_episodes=int(len(np.unique(ep[pair]))),
      ordinary_classes=counts(kept[:,:,0]),paired_classes=counts(ep[pair]))
def preflight():
    dispatch=read(ROOT/'dispatch.json');plan=read(ROOT/'plan.json')
    assert dispatch['plan_hash']==PLAN==digest_file(ROOT/'plan.json')
    assert dispatch['entry_hash']==CLAIMS['pins']['night_generalist_alignment_fit']==digest_file('iteration/night_generalist_alignment_fit.py')
    assert len(plan)==4 and all(p['files']==plan[0]['files']for p in plan)
    assert all(digest_file(k)==v for k,v in plan[0]['files'].items())
    assert len({p['warm']for p in plan})==1
    proof=lineage(Path(plan[0]['warm']))
    assert proof['use_world']and proof['name']=='public-world-2519'
    for a,b in zip(plan[::2],plan[1::2]):
        assert {k for k in a if a[k]!=b[k]}=={'name','perturbed'}and a['perturbed']and not b['perturbed']
        assert a['steps']==1600 and a['cohort']=='uniform'and a['examples']==51200 and a['agreement']==0.
        s=schedule(a['seed'])
        assert (s['draw'],s['keep_draw'],s['pair_sha256'])==(a['expected_draw'],a['expected_keep'],a['pair_hash'])
    return plan
def main():
    torch.set_num_threads(1)
    plan=preflight();job=(ROOT/'job.id').read_text().strip()
    shifts={str(s):schedule(s) for s in (2519,7193)}
    print(shifts)
    runs=[]
    for i,p in enumerate(plan):
        f=ROOT/job/str(i)
        if not (f/'summary.json').exists():continue
        z=load(f/'epoch-1-shard-12.pt')
        info=read(f/'summary.json')
        assert info==z['info']==read(f/'epoch-1-shard-12.json')
        assert z['spec']==p
        s=schedule(p['seed'])
        assert all(info[k]==s[k]for k in ('draw','keep_draw','pair_sha256','opening_examples','near_examples','measured_examples','switches'))
        assert info['sensor_only_perturbed']==p['perturbed']and info['episodes']==802 and info['step']==1600
        assert info['original_examples']==38400 and info['paired_examples']==12800 and info['dev_is_missing_sensors']
        old=load(Path(p['warm']))
        assert set(old['stats'])==set(z['stats']) and all(torch.equal(old['stats'][k],z['stats'][k]) for k in z['stats'])
        assert all(torch.isfinite(v).all()for name in ('context','positions','block','projections')for v in z[name].values())
        assert all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()for k in ('W','b'))
        runs.append(dict(i=i,name=info['name'],weight=digest_file(f/'epoch-1-shard-12.pt'),verified=True))
    print(runs)
    write('alignment-training-'+job+'.json',dict(job=job,controls=shifts,completed=runs,limits='Two continuation draws from one warm checkpoint. Eight sensor-only examples per batch differ in early SE2 offsets, with local wrist and gripper labels fixed. No paired image labels or contact-state recovery trajectories.'))
if __name__=='__main__':main()

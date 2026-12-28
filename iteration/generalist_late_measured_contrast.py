"""Matched preliminary training continuation. The same causal actor serves both fits."""
from pathlib import Path
import os,sys,json,shutil,time,hashlib
import numpy as np
import torch
import generalist_late_data as data
from generalist_late_data import R,ROOT,sha,read,load,allowed
from generalist_late_measured_bank import STUDY,corpus
from generalist_late_measured import DEST as V13,write,CODE
V10=R/'night-generalist-late-fit'
def sources():
    rec=read(STUDY/'bank.json')
    assert rec['split']=='train' and rec['queries']==392 and rec['episodes']==24
    for path,dig in rec['files'].items():assert sha(Path(path))==dig
    return rec
def extend(verify=True):
    sources()
    m=data.build(verify=verify)
    supplement=STUDY/'starts.pt';x=load(supplement)
    assert set(x)==set([*data.FIELDS,*data.LOAD,*data.GAPS])
    index={k:j for j,k in enumerate(map(tuple,m['pairs'].tolist()))}
    nbase=m['n']
    original=data.keys(x)
    ix=torch.tensor([j for j,k in enumerate(original)if k not in index],dtype=torch.long)
    assert len(ix)==299 and len(set(original))==392
    other=torch.tensor([j for j,k in enumerate(original)if k in index],dtype=torch.long)
    same=torch.tensor([index[original[j]]for j in other.tolist()],dtype=torch.long)
    m['layout'].append((supplement,ix,nbase))
    m['pairs']=torch.cat((m['pairs'],torch.stack((x['episode'][ix],x['ix'][ix]),1)))
    m['n']=len(m['pairs'])
    assert len(torch.unique(m['pairs'],dim=0))==m['n']
    for k,v in m['labels'].items():
        if k in (*data.LOAD,*data.GAPS):
            # An overlapping V8 retention-only row can lack V10 labels.
            # Keep its existing invalid mask. Verify every overlap where
            # the frozen bank already carries measured supervision.
            observed=(same>=12832)|m['labels']['clearance_mask'][same].any(1)|m['labels']['motion_mask'][same].any(1)
            assert torch.equal(x[k][other[observed]],v[same[observed]]),k
            assert not v[same[~observed]].any() and (same[~observed]<12832).all()
            add=x[k][ix]
        else:add=torch.zeros((len(ix),*v.shape[1:]),dtype=v.dtype)
        m['labels'][k]=torch.cat((v,add),dim=0)
    m['base_n']=nbase
    return m
def digest(keys):return hashlib.sha256(keys.astype('<i8').tobytes()).hexdigest()
def contrast(m,seed,steps,device='cpu',*,arm):
    assert seed==2519 and steps==1600 and arm in [0,1]
    n=m['base_n'];labels={k:v[:n]for k,v in m['labels'].items()}
    base,rec=data.matched(dict(pairs=m['pairs'][:n],labels=labels),seed,steps)
    pairs,common,_=corpus()
    keys=m['pairs'].numpy();by_id={tuple(z):k for k,z in enumerate(keys.tolist())}
    swap=np.array([[by_id[tuple(point)]for point in z]for z in pairs[:,:,:2].tolist()])
    shared=np.array([by_id[tuple(z)]for z in common.tolist()])
    comparison=np.concatenate((swap,np.repeat(shared[:,None],2,axis=1)),axis=0)
    assert comparison.shape==(285,2)
    schedule=base.numpy().copy()
    rng=np.random.default_rng(seed+2048)
    used=set();audit=[]
    # At most one focused query is replaced per batch. Every supplemental
    # window appears once on each flow branch. Roles never enter the model.
    for parity in (0,1):
        for j in rng.permutation(len(comparison)):
            a,b=comparison[j]
            for _ in range(100):
                row=int(rng.integers(steps));col=int(12+2*rng.integers(6)+parity)
                if row in used or a in schedule[row] or b in schedule[row]:continue
                break
            else:raise AssertionError('No unique matched placement')
            used.add(row);audit.append((row,col,int(j)))
            schedule[row,col]=comparison[j,arm]
    assert len(used)==570 and (np.diff(np.sort(schedule,axis=1),axis=1)>0).all()
    assert len(np.unique(keys[schedule,0]))==802 and digest(keys[schedule[:,:12]])==rec['keep_draw']
    # Distinct names make the base-pool summary and effective replacement
    # counts auditable without pretending both plans draw identical late rows.
    r=dict(base_draw=rec['draw'],keep_draw=rec['keep_draw'],focus_draw=digest(keys[schedule[:,12:]]),
           draw=digest(keys[schedule]),side=['left','right'][arm],late_examples=steps*12,
           paired_entries=2*80,paired_retries=2*27,shared_transfer_starts=len(shared)*2,
           assignment_hash=digest(np.asarray(audit)),late_episodes=len(np.unique(keys[schedule[:,12:],0])))
    return torch.as_tensor(schedule,device=device),r
def preflight(write_stage):
    assert __debug__ and allowed(STUDY) and allowed(ROOT)
    assert data.DEST in [V10,STUDY];data.DEST=STUDY
    torch.set_num_threads(2)
    if write_stage:
        assert not (STUDY/'job.id').exists() and not (STUDY/'plan.json').exists()
        m=read(V10/'motion.json')
        a=V10/'held-motion.pt';b=STUDY/a.name
        if not b.exists():shutil.copyfile(a,b)
        assert sha(b)==m['files'][str(a)]
        m['files'][str(b)]=m['files'].pop(str(a))
        write(STUDY/'motion.json',m)
    m=extend(verify=False)
    receipts=[];samples=[]
    for side in (0,1):
        b,r=contrast(m,2519,1600,arm=side)
        c,ix=data.compact(m,b)
        assert c['n']<26117 and r['late_episodes']==216
        assert torch.equal(c['pairs'][ix],m['pairs'][b])
        samples.append(b)
        receipts.append(dict(receipt=r,expected_keep=r['keep_draw'],expected_draw=r['draw'],subset_windows=c['n'],subset_measured=c['measured']))
    assert torch.equal(samples[0][:,:12],samples[1][:,:12])
    diff=samples[0]!=samples[1]
    assert int(diff.sum())==214 and int(diff[:,::2].sum())==107 and int(diff[:,1::2].sum())==107
    assert receipts[0]['receipt']['assignment_hash']==receipts[1]['receipt']['assignment_hash']
    assert receipts[0]['expected_keep']==receipts[1]['expected_keep']
    pins=[STUDY/'bank.json',STUDY/'motion.json',STUDY/'held-motion.pt',Path(__file__),
          CODE/'night_generalist_load_handoff.py',CODE/'generalist_late_measured_bank.py',
          CODE/'generalist_late_measured.py',CODE/'night_generalist_late_fit.py']
    files={str(p):sha(p) for p in pins}
    for p in pins:
        if p.suffix=='.py':compile(p.read_text(),str(p),'exec')
    proof=dict(split='train',matched_positions=214,total=38400,records=receipts,files=files)
    if write_stage:write(STUDY/'prepared.json',proof)
    assert read(STUDY/'prepared.json')==proof
    print('Preflight matched exactly 214 changed queries, 356 shared handoff examples, no changed retention rows',receipts,flush=True)
    return proof
def plan(write_plan):
    if write_plan:assert not (STUDY/'job.id').exists() and not (STUDY/'plan.json').exists()
    v=read(V13/'plan.json')[1]
    assert v['relative_loss']==0. and v['seed']==2519 and not v['prior_pos'] and not v['prior_rot']
    proof=preflight(False)
    files={p:k for p,k in v['files'].items() if Path(p) not in [V13/'held-motion.pt',V13/'motion.json']}
    files.update(proof['files'])
    for k in (V13/'plan.json',STUDY/'prepared.json'):files[str(k)]=sha(k)
    for p,d in files.items():assert sha(Path(p))==d
    rows=[]
    for record in proof['records']:
        side=record['receipt']['side']
        assert record['expected_keep']==v['expected_keep'] and record['receipt']['base_draw']==v['expected_draw']
        rows.append(dict(v,**record,name='transfer-'+side+'-2519',files=files))
    if write_plan:write(STUDY/'plan.json',rows)
    assert read(STUDY/'plan.json')==rows
    print('PASS',STUDY,sha(STUDY/'plan.json'),flush=True)
if __name__=='__main__':
    assert sys.argv[1:]in (['--stage'],['--plan'],['--check'])
    if sys.argv[1]=='--stage':preflight(True)
    else:plan(sys.argv[1]=='--plan')


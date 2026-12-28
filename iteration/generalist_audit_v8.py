"""Independent audit of opening continuations. Reconstruct schedules on CPU."""
from pathlib import Path
from functools import lru_cache
import numpy as np,torch,hashlib,sys
from generalist_audit import BASE,D,write,read,require
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import CACHE,unpack,NORM
import generalist_audit_v6 as warm
ROOT=BASE/'night-generalist-open'
BANK=BASE/'generalist/opening-bank-v2'
OPEN=BASE/'generalist-render/opening-v1'
ENTRY='iteration/night_generalist_open_fit.py'
PINS={**warm.PINS,ENTRY:'0356ec718ccc9de635f290c7c17c1b9c52b0d984f42c2bb5582eb72440767e64',
      'iteration/generalist_opening_starts.py':'23aa2c3fb278c8442d4e9a919ceefb9580ec56a6caec209a8e437fb5ec380a73'}
PLAN='ba140c43fd8923817e862967fd197a185052b609192223d1b06fa14d45d50a53'
@lru_cache(maxsize=1)
def design():
    spec=read(ROOT/'plan.json')
    assert digest_file(ROOT/'plan.json')==PLAN
    launch=read(ROOT/'dispatch.json')
    assert launch['entry_hash']==PINS[ENTRY] and launch['plan_hash']==PLAN
    assert len(spec)==18 and len({s['name']for s in spec})==18
    s=spec[0]
    assert all(digest_file(k)==v for k,v in PINS.items())
    base=warm.training(Path(s['warm']))
    assert s['files'][s['warm']]==base['sha256'] and base['name']=='forecast-grounded-2519'
    assert all(digest_file(f)==h for f,h in s['files'].items())
    old=warm.design()[0][0]
    for v in spec:
        assert v['files']==s['files'] and v['warm']==s['warm']
        assert all(v[k]==x for k,x in old.items()if k not in {'seed','files','name','agreement','examples','expected_draw','switches','measured_windows'})
        assert v['scene_loss']==.8 and v['agreement']==0 and v['multiplier']==.42
        assert v['steps']==1600 and v['batch']==24 and v['examples']==38400
        assert v['subset_windows']==26117 and v['subset_measured']==8720
    for seed in (2519,7193):
        recipes=[r for r in spec if r['seed']==seed]
        assert len(recipes)==9 and len({r['expected_keep']for r in recipes})==1
        for c in ('mixed','far','near','left','uniform'):
            u=[r for r in recipes if r['cohort']==c]
            assert sorted(r['relative_loss']for r in u)==([0.]if c=='uniform'else[0.,.55])
            assert len({r['expected_draw']for r in u})==1
    return spec
def mmap(path):return torch.load(path,weights_only=True,mmap=True,map_location='cpu')
def bank(full=False):
    meta=read(BANK/'index.json')
    rows=read(OPEN/'index.json')['records']
    train={int(r['episode']):r['action_hash']for r in read(CACHE/'manifest.json')if r['split']=='train'}
    assert all(r['split']=='train'and r['action_hash']==train[r['episode']]for r in rows)
    assert len(train)==len(rows)==802
    entries={r['episode']:r for r in rows}
    marks=('episode','ix','keep','early','near','exact','style','edge','gap_mask')
    data={k:[]for k in marks}
    starts=[]
    for shard in meta['parts']:
        path=Path(shard['path'])
        assert path.parent==BANK
        if full:assert digest_file(path)==shard['sha256']
        z=mmap(path)
        for k in marks:data[k].append(z[k].numpy())
        assert z['gap'].shape==(shard['n'],6,2,3)
        assert torch.isfinite(z['gap']).all()and z['gap'][~z['gap_mask']].count_nonzero()==0
        assert not torch.any(z['gap_mask'][~z['exact']])
        for ep in z['episode'].unique().tolist():
            m=z['episode']==ep
            k=z['ix'][m]
            assert k.unique().numel()==len(k)and int(z['keep'][m].sum())==16
            r=entries[ep]
            assert (z['style'][m]==r['style']).all()and (z['exact'][m]==r['measured']).all()
            assert (z['feedback'][m,16:]==z['context'][m,95:98]).all()
            if (k==0).any():
                assert not z['feedback'][m][k==0].any()
                if not z['context'][m][k==0,18:95].any():starts.append(ep)
            if full:
                label=OPEN/'train'/f'{ep:03}.pt'
                assert digest_file(label)==r['sha256']
                src=mmap(label)
                assert src['episode']==ep and src['split']=='train'and src['action_hash']==train[ep]
                ix=k[:,None]+torch.tensor([0,4,8,12,15,48])
                valid=ix<len(src['pads'])
                ix=ix.clamp_max(len(src['pads'])-1)
                hit=valid[:,:,None]&src['pad_mask'][ix]
                assert torch.equal(hit,z['gap_mask'][m])
                assert torch.equal(src['pads'][ix][hit],z['gap'][m][hit])
                assert src['approach_mask'][k][z['early'][m]].all()
    ds={k:np.concatenate(v) for k,v in data.items()}
    assert len(np.unique(ds['episode']))==802 and len(ds['ix'])==26117 and ds['exact'].sum()==8720
    assert int(ds['keep'].sum())==12832 and np.all(~ds['near']|ds['early'])
    ds['zero']=np.isin(ds['episode'],starts)
    ds['approach']=np.array([0<=tick<=entries[ep]['stop']and entries[ep]['style']>=0 for ep,tick in zip(ds['episode'],ds['ix'])])
    ds['onset']=np.array([entries[ep]['onset']for ep in ds['episode']])
    return ds

def recreate(d,seed,cohort):
    rng=np.random.default_rng(seed+751)
    n=1600
    def sample(pool,count):
        ys=[]
        while count:
            idx=rng.permutation(pool)[:count]
            assert len(idx)>0
            ys.extend(idx);count-=len(idx)
        return np.asarray(ys)
    ep=d['episode']
    keep=sample(np.flatnonzero(d['keep']),12*n).reshape(-1,12)
    if cohort=='uniform':
        focus=sample(np.flatnonzero(d['keep']),12*n).reshape(-1,12)
        chosen=[]
    else:
        eligible=d['near'].copy()
        if cohort!='mixed':eligible &= d['style']=={'left':0,'far':1,'near':2}[cohort]
        chosen=np.concatenate([rng.choice(np.unique(ep[eligible&(d['exact']==flag)]),m,replace=False)
                               for flag,m in ((True,26),(False,52))])
        focus=[]
        for tag in ('early','near'):
            group=sample(chosen,6*n)
            x=np.full(len(group),-1)
            for i in chosen:x[group==i]=sample(np.flatnonzero(d[tag]&(ep==i)),int((group==i).sum()))
            assert np.all(x>=0)
            focus.append(x.reshape(-1,6))
        focus=np.hstack(focus)
    order=np.random.default_rng(seed+860).random((n,2,12)).argsort(-1)
    plan=np.stack((keep,focus),1)[np.arange(n)[:,None,None],np.arange(2)[None,:,None],order].reshape(n,24)
    def sign(idx):
        arr=np.stack((ep[idx],d['ix'][idx]),-1).astype('<i8')
        return hashlib.sha256(arr.tobytes()).hexdigest()
    return dict(draw=sign(plan),keep_draw=sign(plan[:,:12]),focus=dict(episodes=chosen.tolist())if len(chosen)else {},
        opening_examples=int(d['early'][plan].sum()),near_examples=int(d['near'][plan].sum()),
        measured_examples=int(d['exact'][plan].sum()),switches=int(d['edge'][plan].astype(bool).sum()),
        actual_approach=int(d['approach'][plan].sum()),retention_approach=int(d['approach'][keep].sum()),
        with_gap=int(d['gap_mask'][plan].any((2,3)).sum()),resets=int((d['ix'][plan]==0).sum()),
        exact_zero_resets=int(((d['ix'][plan]==0)&d['zero'][plan]).sum()),
        unique_focus=int(np.unique(focus).size),zero_focus_episodes=int(len(np.unique(ep[focus][d['zero'][focus]]))),
        median_onset=float(np.median(d['onset'][focus])))
def schedules(full=False):
    spec=design()
    ds=bank(full)
    out={}
    for r in spec:
        s=str(r['seed'])+'-'+r['cohort']
        if s not in out:out[s]=recreate(ds,r['seed'],r['cohort'])
        y=out[s]
        assert y['draw']==r['expected_draw']and y['keep_draw']==r['expected_keep']
        print(r['name'],*[y[k] for k in ['retention_approach','with_gap','unique_focus','zero_focus_episodes','exact_zero_resets','median_onset']],flush=True)
    write('v8-schedules.json',dict(plan=PLAN,draws=out,full=full,unique_zero=int(np.unique(ds['episode'][ds['zero']]).size)))

def job():return (ROOT/'job.id').read_text().strip()
def training(path,complete=True):
    require(path.parents[2].resolve()==ROOT.resolve() and path.parents[1].name==job(),'invalid V8 fit')
    s=design()[int(path.parent.name)]
    code=read(D/'v8-schedules.json')
    assert code['plan']==PLAN
    receipt=code['draws'][str(s['seed'])+'-'+s['cohort']]
    info=read(path.with_suffix('.json'))
    assert info==read(path.parent/'summary.json')
    assert info['name']==s['name'] and info['warm']==s['warm']
    assert info['windows']==26117 and info['observer_windows']==8720
    assert info['step']==1600 and info['examples']==38400
    assert info['source_windows']==366173 and info['pairs']==0
    for key in ('draw','keep_draw','focus','opening_examples','near_examples','measured_examples','switches'):
        assert info[key]==receipt[key],key
    proof=parameter_checks(path,s,info,True)
    proof.update(scene_loss=s['scene_loss'],frame=s['frame'],observer_windows=info['observer_windows'],
                 agreement=s['agreement'],switches=info['switches'],pairs=0,cohort=s['cohort'],
                 relative_loss=s['relative_loss'],draw=info['draw'],keep=info['keep_draw'],
                 warm=s['warm'],warm_sha256=s['files'][s['warm']])
    return proof
def checkpoints():
    cards={}
    for i,s in enumerate(design()):
        p=ROOT/job()/str(i)
        if not (p/'summary.json').exists():continue
        proof=training(p/'epoch-1-shard-12.pt')
        cards[str(i)]=dict(through=1,checkpoints={'12':proof})
    write('open-training-'+job()+'.json',dict(job=job(),cards=cards))
    print('Verified',job(),list(cards))
def parameter_checks(path,spec,info,complete):
    z=unpack(path)
    require(z['spec']==spec and z['info']==info,'metadata mismatch')
    if complete:require(info['episodes']==802 and info['epochs_completed']==1,'not a full training epoch')
    assert design()[int(path.parent.name)]==spec
    old=mmap(spec['warm'])
    assert set(old)==set(z) and 'metric' not in z
    for block in ('context','positions','projections','block'):
        assert set(old[block])==set(z[block])
        assert any(not torch.equal(old[block][k],v)for k,v in z[block].items()),block
    control=read(D/'trajectory-moments.json')['hashes']
    require(all(digest_file(p)==control[str(p)] for p in NORM),'training statistic file changed')
    ref=warm.moments(spec)
    require(set(ref)==set(z['stats']) and all(torch.equal(v,z['stats'][k]) for k,v in ref.items()),
            'wrong pose moments')
    require(all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()
                for k in ('W','b')),'padding changed')
    require(all(torch.isfinite(v).all() for k in ('projections','positions','block','context')
             for v in z[k].values()),'nonfinite weights')
    require(z['context']['s.0.weight'].shape[1]==510,'wrong prior feature width')
    params=z['context']
    assert params['location.weight'].shape==(3,256)
    assert params['interaction.2.weight'].shape==(90,256)
    assert params['plan.0.weight'].shape==(256,126)
    assert params['visual.0.weight'].shape==(384,3072)
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
           prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
           history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'])



if __name__=='__main__':
    torch.set_num_threads(1)
    if '--check' in sys.argv or '--full' in sys.argv:schedules('--full' in sys.argv)
    if '--training' in sys.argv:checkpoints()

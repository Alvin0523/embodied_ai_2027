"""Development-only paired swaps of complete GR00T inputs. No action or scoring interface."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from generalist_data import D,J,ROOT
from generalist_audit import read,require
from night_start import allowed

OUT=Path('out/recheck/night-generalist-modality')
FIT=Path('out/recheck/night-generalist-fit')
RUN='94515'
ORIGINS=[0,24,72,120,144,216,288,360,432,504,576,648,720,864,1080,1296,1872,2376,2880,3312]
CASES=('unaltered','identity','vision','proprioception','passive','drive_wheel','both')
FIELDS=('state','context','vl','att','image')
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix('.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    temp.replace(p)
def unpack(f):return torch.load(f,map_location='cpu',mmap=True,weights_only=True)
def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def matched():
    rows=[r for r in read(D/'manifest.json') if r['split']=='dev']
    assert len(rows)==49 and len(set(r['episode'] for r in rows))==49
    observations=[]
    indexes=[]
    for r in rows:
        i=int(r['episode'])
        f=unpack(D/f'{i:03}.pt')
        assert (f['episode']==i).all() and f['dev'].all()
        at=torch.searchsorted(f['ix'],torch.tensor(ORIGINS))
        assert f['ix'][at].tolist()==ORIGINS
        indexes.append(at.tolist())
        observations.append(f['context'][at])
    stats=unpack(D/'stats.pt')
    x=torch.stack(observations)
    h=((x-stats['hm'])/stats['hs']).reshape(49,20,5,98)
    # Match only permitted measurements. Targets, images, wheel angles and passive
    # measurements are left out. The same donor is used for all 20 time points.
    keys=torch.cat([h[:,:,:,:18],h[:,:,:,18+65:18+66],h[:,:,:,18+69:18+70],h[:,:,:,95:98]],dim=3)
    keys=keys.clamp(-5,5).reshape(49,-1).numpy()
    cost=np.square(keys[:,None]-keys[None]).mean(2)
    batch=np.array([int(r['batch']) for r in rows])
    cost[batch[:,None]!=batch[None]]=np.inf
    np.fill_diagonal(cost,np.inf)
    who,give=linear_sum_assignment(cost)
    assert np.array_equal(who,np.arange(49)) and (who!=give).all() and (batch[give]==batch).all()
    ids=[int(r['episode']) for r in rows]
    return dict(episodes=ids,batches=batch.tolist(),query_ticks=ORIGINS,indices=indexes,
             donor_row=give.tolist(),donor_episode=[ids[g] for g in give],
             paired_mse=cost[who,give].tolist(),eligible_mse_mean=float(cost[np.isfinite(cost)].mean()))

def pack(pair,device):
    parts=[]
    for i,at in zip(pair['episodes'],pair['indices']):
        d=unpack(D/f'{i:03}.pt')
        f=unpack(J/f'{i:03}.pt')
        assert (f['episode']==i).all() and d['dev'].all() and torch.equal(f['ix'],d['ix'])
        x={k:(d if k in ('context','target') else f)[k][at].to(device) for k in FIELDS+('target',)}
        assert x['state'].shape==(len(at),132) and (x['image'].sum(1)==192).all()
        parts.append(x)
    tensors={k:torch.cat([d[k] for d in parts]) for k in parts[0]}
    donor=torch.tensor(pair['donor_row'],device=device)[:,None]*20+torch.arange(20,device=device)
    donor=donor.flatten()
    assert (donor!=torch.arange(980,device=device)).all() and donor.unique().numel()==980
    return tensors,donor

def sample(data,i,j,name):
    assert name in CASES
    ids=i if name in ('unaltered','identity') else j
    both=name in ('identity','both')
    out={}
    for key in FIELDS:
        change=both or (name=='vision' and key in ('vl','att','image')) or (
            name=='proprioception' and key in ('state','context'))
        out[key]=data[key][ids if change else i]
    if name in ('drive_wheel','passive'):
        lo,hi=(1,5) if name=='drive_wheel' else (6,46)
        out['state'][:,lo:hi]=data['state'][j,lo:hi]
        # Swap current and all lagged differences for this coordinate group.
        x=out['context'].reshape(len(i),5,98)
        y=data['context'][j].reshape_as(x)
        x[:,:,lo+18:hi+18]=y[:,:,lo+18:hi+18]
    return out


def loops(pair):
    groups=[]
    todo=set(range(49))
    while todo:
        j=min(todo)
        members=[]
        while j in todo:
            members.append(j)
            todo.remove(j)
            j=pair['donor_row'][j]
        assert len(members)>=2 and j==members[0]
        groups.append(members)
    return groups

def measure(pair,outputs,target,donor):
    # Everything below is evaluation. Every model call is finished before any label comparison.
    ref=outputs['unaltered']
    def error(v):return float(v.abs().max())
    id_err=error(ref-outputs['identity'])
    both_err=error(ref[donor]-outputs['both'])
    require(id_err<1.e-5 and both_err<1.e-5,'control outputs differ')
    groups=loops(pair)
    rng=np.random.default_rng(1234)
    reps=rng.integers(len(groups),size=(1000,len(groups)))
    counts=np.bincount((reps+np.arange(1000)[:,None]*len(groups)).flatten(),minlength=1000*len(groups)).reshape(1000,-1)
    assigned=np.zeros((len(groups),49))
    for i,members in enumerate(groups):assigned[i,members]=1
    weights=counts@assigned
    weights/=weights.sum(1)[:,None]
    def describe(x):
        episode=x.mean(dim=(1,2)).numpy()
        return dict(mean=float(episode.mean()),cycles_p025_p975=np.quantile(weights@episode,[.025,.975]).tolist(),
            positive=int((episode>0).sum()))
    out=dict(controls=dict(identity_max=id_err,both_max=both_err),cycles=len(groups),segments={})
    # A donor projection of 1 means a shift equal to the entire vector from
    # recipient to donor labels. Near-zero donor gaps cannot dominate this ratio.
    for segment,columns in [('all',slice(None)),('approach',slice(0,5)),('opening',slice(5,11)),('later',slice(11,20))]:
        res={}
        def extract(t,ix):
            return t[:,:4,ix].reshape(49,20,4,-1)[:,columns]
        for name,ix,scale in [('left_mm',slice(0,3),1000.),('right_mm',slice(3,6),1000.),
              ('body',slice(18,21),1.),('turn',slice(20,21),1.),('right_grip',slice(22,23),1.)]:
            y=extract(target,ix)
            alt=extract(target[donor],ix)
            base=extract(ref,ix)
            norm=lambda x:x.norm(dim=-1)*scale
            before=norm(base-y)
            distance=alt-y
            denom=distance.square().sum()
            metrics=dict(base_error=float(before.mean()),donor_gap=float(norm(distance).mean()))
            for case in CASES[2:-1]:
                guess=extract(outputs[case],ix)
                shift=guess-base
                metrics[case]=dict(error_change=describe(norm(guess-y)-before),
                    prediction_change=float(norm(shift).mean()),
                    projection=float((shift*distance).sum()/denom) if denom>1.e-8 else None)
            res[name]=metrics
        out['segments'][segment]=res
    return out

def check():
    torch.set_num_threads(1)
    pair=matched()
    x,donor=pack(pair,'cpu')
    idx=torch.arange(980)
    checks={}
    for name in CASES:
        for i in idx.split(20):
            q=sample(x,i,donor[i],name)
            assert set(q)==set(FIELDS)
            for field in FIELDS:
                if name in ('passive','drive_wheel') and field in ('state','context'):
                    lo,hi=(1,5) if name=='drive_wheel' else (6,46)
                    cols=torch.zeros(q[field].shape[1],dtype=torch.bool)
                    if field=='state':cols[lo:hi]=True
                    else:
                        for off in range(18,490,98):cols[off+lo:off+hi]=True
                    assert torch.equal(q[field][:,cols],x[field][donor[i]][:,cols])
                    assert torch.equal(q[field][:,~cols],x[field][i][:,~cols])
                    continue
                source=name=='both' or (name=='vision' and field in ('vl','image','att')) or (
                            name=='proprioception' and field in ('state','context'))
                assert torch.equal(q[field],x[field][donor[i] if source else i])
        checks[name]=True
    toy={k:x['target'][donor] if k in ('vision','both') else x['target'] for k in CASES}
    mock=measure(pair,toy,x['target'],donor)
    assert abs(mock['segments']['all']['left_mm']['vision']['projection']-1)<1.e-6
    assert mock['segments']['all']['right_mm']['passive']['prediction_change']==0
    assert all(checks.values())
    print('PASS CPU',len(pair['episodes']),len(donor),len(loops(pair)),checks,flush=True)
    return pair

def plan():
    assert not (OUT/'job.id').exists() and not (OUT/'dispatch.json').exists()
    pair=check()
    save(OUT/'matches.json',pair)
    files=['iteration/night_generalist_modality.py','iteration/generalist_audit.py','iteration/geometry.py',
           'iteration/kinematics.json','iteration/generalist_data.py','iteration/generalist_codec.py',
           'iteration/generalist_model.py','iteration/joint_model.py','iteration/joint_features.py',
           'iteration/ground_native.py','iteration/ground_data.py','eval_galbot.py',str(OUT/'matches.json'),
           str(D/'stats.pt'),str(D/'manifest.json')]
    seals={k:digest(Path(k)) for k in files}
    trained=read(FIT/'plan.json')
    archived=read(Path('out/recheck/generalist-audit/draws-checked.json'))
    assert archived['job']==RUN
    rows=[]
    for i,spec in enumerate(trained):
        p=FIT/RUN/str(i)/'epoch-1-shard-12.pt'
        expected=archived['checkpoints'][f'{i}-12']
        assert expected['episodes']==802 and expected['name']==spec['name']
        assert all(v==digest(Path(k)) for k,v in spec['files'].items())
        rows.append(dict(kind='dev',study='modality',name=spec['name'],files=seals,checkpoint=str(p),
                         sha256=expected['sha256'],queries=980))
    assert len(rows)==8
    save(OUT/'plan.json',rows)
    print('Ready',len(rows),'cards',len(loops(pair)),'episode cycles',flush=True)


@torch.inference_mode()
def evaluate():
    from generalist_model import Expert
    from eval_galbot import ck
    assert os.environ['ECM_EXPERIMENT']==OUT.name and allowed(OUT) and allowed(ROOT)
    assert str(ck)=='pilot/batch-1798098725/checkpoints/001000/pretrained_model'
    idx=int(os.environ['SLURM_ARRAY_TASK_ID'])
    spec=read(OUT/'plan.json')[idx]
    assert all(digest(Path(k))==v for k,v in spec['files'].items())
    path=Path(spec['checkpoint'])
    assert digest(path)==spec['sha256']
    state=unpack(path)
    assert state['info']['episodes']==802 and state['spec']['name']==spec['name']
    dest=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(idx)
    dest.mkdir(parents=True)
    pair=read(OUT/'matches.json')
    assert pair['query_ticks']==ORIGINS
    model=Expert(state['spec'],weights=state)
    x,donor=pack(pair,'cuda')
    assert len(donor)==spec['queries']==980
    outputs={}
    for name in CASES:
        assert allowed(OUT) and allowed(ROOT)
        pred=[]
        for i in torch.arange(980,device='cuda').split(20):
            pred.append(model.predict(sample(x,i,donor[i],name)))
        y=torch.cat(pred).cpu()
        assert y.shape==(980,16,24) and torch.isfinite(y).all()
        outputs[name]=y
        print('Processed',name,len(y),flush=True)
    target=x['target'].cpu()
    index=donor.cpu()
    np.savez(dest/'measurements.npz',target=target.numpy(),donor=index.numpy(),
             **{k:v.numpy() for k,v in outputs.items()})
    summary=dict(name=spec['name'],study='modality',windows=len(index),episodes=49,sha256=spec['sha256'],
                 **measure(pair,outputs,target,index))
    save(dest/'summary.json',summary)
    print('PASS',spec['name'],summary['controls'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--plan']:plan()
    else:evaluate()


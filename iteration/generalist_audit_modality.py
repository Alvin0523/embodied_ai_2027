"""Independent CPU reduction of controlled development-only GR00T input swaps."""
from pathlib import Path
import numpy as np
import torch
from generalist_audit import BASE,D,read,write,require,sha
from generalist_audit_draws import CACHE,unpack

ROOT=BASE/'night-generalist-modality'
GROUPS=('vision','proprioception','passive','drive_wheel')

def canonical(match):
    rows=read(CACHE/'manifest.json')
    assert [int(r['episode']) for r in rows if r['split']=='dev']==match['episodes']
    ids=np.asarray(match['donor_row'])
    assert sorted(ids.tolist())==list(range(49)) and np.all(ids!=np.arange(49))
    assert np.array_equal(np.array(match['batches'])[ids],match['batches'])
    indices=ids[:,None]*20+np.arange(20)
    y=[]
    for ep,idx in zip(match['episodes'],match['indices']):
        d=unpack(CACHE/f'{ep:03}.pt')
        assert d['dev'].all() and d['ix'][idx].tolist()==match['query_ticks']
        y.append(d['target'][idx].numpy())
    # Connected components include both recipient and donor for every comparison.
    same=(np.arange(49)[None,:]==ids[:,None])|np.eye(49,dtype=bool)
    for _ in range(6):same=same@same
    unique=np.unique(same,axis=0).astype(float)
    assert len(unique)==24 and (unique.sum(0)==1).all()
    rng=np.random.default_rng(74207)
    counts=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),4096)
    w=counts@unique
    w/=w.sum(1)[:,None]
    return np.concatenate(y),indices.flatten(),w

def diagnostics(y,donor,w,folder,expected):
    info=read(folder/'summary.json')
    assert info['name']==expected['name'] and info['sha256']==expected['sha256']
    assert info['windows']==980 and info['episodes']==49 and info['cycles']==24
    with np.load(folder/'measurements.npz') as f:
        assert np.array_equal(f['target'],y) and np.array_equal(f['donor'],donor)
        baseline=f['unaltered']
        assert baseline.shape==(980,16,24) and np.isfinite(baseline).all()
        m=dict(self_max=float(abs(f['identity']-baseline).max()),donor_max=float(abs(f['both']-baseline[donor]).max()))
        assert max(m.values())<1.e-5
        values={k:f[k] for k in GROUPS}
    out=dict(controls=m,name=info['name'],metrics={})
    def effect(z):
        ep=z.mean(axis=(1,2))
        return [float(ep.mean()),*np.percentile(w@ep,[2.5,97.5]).tolist()]
    for label,at in [('all',slice(None)),('approach',slice(0,5)),('opening',slice(5,11)),('later',slice(11,20)),('reset',slice(0,1))]:
        measures={}
        for key,columns,scale in [('right_mm',slice(3,6),1000),('left_mm',slice(0,3),1000),
                                  ('body',slice(18,21),1),('grip',slice(22,23),1)]:
            extract=lambda a:a[:,:4,columns].reshape(49,20,4,-1)[:,at].astype(float)
            norm=lambda x:np.linalg.norm(x,axis=-1)*scale
            truth=extract(y)
            ref=extract(baseline)
            distance=norm(ref-truth)
            alt=extract(y[donor])-truth
            before=float(distance.mean())
            report=dict(base=before,gap=float(norm(alt).mean()))
            for mode,pred in values.items():
                assert pred.shape==baseline.shape and np.isfinite(pred).all()
                new=extract(pred)
                change=norm(new-truth)-distance
                denom=np.square(alt).sum()
                est=dict(delta=effect(change),shift=effect(norm(new-ref)),projection=
                         float(((new-ref)*alt).sum()/denom) if denom>1.e-8 else None)
                if label!='reset':
                    src=info['segments'][label]['right_grip' if key=='grip' else key][mode]
                    assert abs(src['error_change']['mean']-est['delta'][0])<2.e-4
                    assert abs(src['prediction_change']-est['shift'][0])<2.e-4
                report[mode]=est
            measures[key]=report
        out['metrics'][label]=measures
    return out

def main():
    torch.set_num_threads(1)
    jid=(ROOT/'job.id').read_text().strip()
    manifest=read(ROOT/'plan.json')
    dispatch=read(ROOT/'dispatch.json')
    assert sha((ROOT/'plan.json').read_bytes())==dispatch['plan_hash']
    assert sha(Path('iteration/night_generalist_modality.py').read_bytes())==dispatch['entry_hash']
    assert len(manifest)==8 and all(sha(Path(k).read_bytes())==v for k,v in manifest[0]['files'].items())
    match=read(ROOT/'matches.json')
    y,idx,w=canonical(match)
    report=dict(job=jid,episodes=49,donor_cycles=24,windows=980,arms='first four predicted actions',
            limits='4096 percentile bootstrap replicates of whole donor cycles. Pairing is fixed within recording batch. Times label windows, never inferred task state. A swap measures dependence in an artificial intervention. It does not rank simulator success.',
            estimates='delta and shift each report mean, p2.5, p97.5. Positive delta means worse error after swapping. Shift is change in prediction regardless of accuracy.',
            profiles={})
    for i,spec in enumerate(manifest):
        folder=ROOT/jid/str(i)
        if not (folder/'summary.json').exists():continue
        result=diagnostics(y,idx,w,folder,spec)
        report['profiles'][str(i)]=result
        a=result['metrics']['all']['right_mm']
        b=result['metrics']['approach']['body']
        print(i,spec['name'],'right',np.round([a[g]['delta'][0] for g in GROUPS],3),
             'body early',np.round([b[g]['delta'][0] for g in GROUPS],4),flush=True)
    write(f'modality-{jid}.json',report)
if __name__=='__main__':main()


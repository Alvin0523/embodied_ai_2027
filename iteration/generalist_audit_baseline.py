"""Offline provenance and first-grip audit of the historical GR00T training path."""
import csv,glob,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import torch
from safetensors.torch import load_file
from geometry import fk
from generalist_codec import encode

D=Path('out/recheck/generalist-audit')
H=Path('pilot/batch-1798098725/checkpoints/001000/pretrained_model')
def read(f):return json.loads(f.read_text())
def td(f):return torch.load(f,mmap=True,weights_only=True,map_location='cpu')
def quant(x):return np.quantile(x,[.05,.5,.95,.99],axis=0).round(5).tolist()
def pilot(manifest):
    config=read(H/'train_config.json')
    src=Path(config['dataset']['root'])
    assert src.resolve()==Path('pilot/batch1_16').resolve()
    assert config['steps']==config['policy']['max_steps']==1000
    assert config['scheduler']['num_warmup_steps']==50
    assert config['policy']['chunk_size']==16 and config['policy']['n_action_steps']==16
    hashes={}
    for r in manifest:
        hashes.setdefault(r['action_hash'],[]).append((int(r['episode']),r['split']))
    records=[]
    lengths=[]
    for f in sorted((src/'data').rglob('*.parquet')):
        tab=pq.read_table(f,columns=['episode_index','action'])
        a=np.stack(tab.column('action').to_numpy()).astype(np.float32)
        ep=tab.column('episode_index').to_numpy()
        for idx in np.unique(ep):
            data=a[ep==idx]
            digest=hashlib.sha256(data.tobytes()).hexdigest()
            assert digest in hashes and all(split=='train' for _,split in hashes[digest])
            records.extend(hashes[digest])
            lengths.append(len(data))
    assert len(records)==16 and len(set(records))==16
    return dict(source=str(src),steps=config['steps'],warmup=config['scheduler']['num_warmup_steps'],
         model=config['policy']['base_model_path'],episode_hash_matches=records,rows=sum(lengths),
         held_demo_matches=0,dev_matches=0)


def pilot96(manifest):
    rows=[r for r in manifest if r['pool']=='pilot96']
    assert len(rows)==96 and all(r['split']=='train' for r in rows)
    assert not {r['action_hash'] for r in rows}&{r['action_hash'] for r in manifest if r['split']!='train'}
    root=Path('out/joint-pilot')
    checkpoint=td(root/'models'/'1-3000.pt')
    info=checkpoint['info']
    assert info==read(root/'models'/'1-3000.json') and info['mode']=='lastblock' and info['seed']==27
    weights=[]
    encoded=[]
    for r in rows:
        i=int(r['episode'])
        src=td(root/'features'/f'{i:03d}.pt')
        assert (src['episode']==i).all()
        weights.append(1.+(src['offset'].abs()<48).float()+.5*(src['ix']<350).float())
        encoded.append(encode(src['y']))
    w=torch.cat(weights)
    z=torch.cat(encoded)
    draw=torch.multinomial(w,info['step']*12,replacement=True,generator=torch.Generator().manual_seed(info['seed']))
    assert hashlib.sha256(draw.numpy().tobytes()).hexdigest()==info['draw_hash']
    mu=z.mean((0,1))
    sd=z.std((0,1)).clamp_min(.005)
    mu[21:]=0
    sd[21:]=1
    stats=checkpoint['stats']
    delta=max(float((v-stats[k]).abs().max()) for k,v in [('mu',mu),('sd',sd)])
    assert delta<5.e-6
    assert all(torch.equal(stats[k],fn(z[:,:,:6],dim=(0,1))) for k,fn in [('lo',torch.amin),('hi',torch.amax)])
    return dict(source=str(root/'models'/'1-3000.pt'),episodes=[int(r['episode']) for r in rows],
                windows=len(z),draw_sha=info['draw_hash'],max_normalization_error=delta,
                draw_count=len(draw),held_demo_matches=0,dev_matches=0)


def old():
    rows=[]
    parent=td('out/joint-drive/models/0-3000.pt')['stats']
    for f in sorted(Path('out/transfer/results').glob('screen-[0-3]-*/summary.json')):
        r=read(f)
        assert not r['cut'] and r['assisted_demo'] is None
        model=td(Path('out/transfer/models')/str(r['model'])/('0-'+str(r['step'])+'.pt'))
        assert all(torch.equal(parent[k],v) for k,v in model['stats'].items())
        assert parent['mu'][22]==0. and parent['sd'][22]==1.
        with np.load(f.parent/'trace.npz') as z:
            y=z['cmd']; poses=z['pose']
        first=int(np.flatnonzero(y[:,15]<0)[0]); k=first//4
        t=np.arange(4,first+1,4)
        diff=y[t-1,:14].reshape(-1,2,7)[:,:,:3]-poses[t//4]
        mag=np.linalg.norm(diff,axis=2)
        rows.append(dict(archive=f.parent.name,trial=r['model'],first_close=first,
               first_1cm=r['scores'].get('1a_lid_lifted_1cm'),closed_fraction_after_first=float(np.mean(y[first:,15]<0)),
               preclose_lag_mm=(1000*mag[-1]).round(1).tolist(),peak_abs_preclose_lag_mm=float(1000*abs(diff).max()),
               clipped_feedback_fraction=float((abs(diff)>.20).mean()),
               clipped_wrist_ticks=int(r['limited']),dev_early_close_rate=model['info']['dev']['initial']['close_rate']))
    return rows


def distribution(manifest):
    state=load_file(next(H.glob('policy_preprocessor_*.safetensors')))
    lo,hi=[state['observation.state.'+k] for k in ('min','max')]
    stats=td('out/joint-drive/models/0-3000.pt')['stats']
    chunks=[]
    counts={}
    for i,r in enumerate(manifest):
        if r['split']!='train':continue
        d=td('out/joint-pilot/features/%03d.pt'%int(r['episode']))
        assert (d['episode']==int(r['episode'])).all()
        take=(d['ix']>0)&(d['ix']<=160)
        z=encode(d['y'][:,0])
        x=((z-stats['mu'])/stats['sd'])
        chunks.append((d['raw'][take],d['prev'][take],d['state'][take],z[take],x))
        counts[int(r['episode'])]=len(d['ix'])
    raw,prev,pre,early,z=map(torch.cat,zip(*chunks))
    w=fk(raw)[:,0,:,:3,3]
    lag=prev[:,:14].view(-1,2,7)[:,:,:3]-w
    active=(hi-lo)>1.e-6
    outside=((raw<lo)|(raw>hi))[:,active]
    return dict(train_episodes=len(counts),windows=sum(counts.values()),early_n=len(early),
        early_close_rate=float((early[:,22]>0).float().mean()),wrist_lag_mm_q05_50_95_99=quant(1000*lag.norm(dim=2).numpy()),
        prev_clipped=float((lag.abs()>.20).float().mean()),action_saturation_per_dim=(z.abs()>7).float().mean(0).numpy().round(6).tolist(),
        state_outside_active_ratio=float(outside.float().mean()),active_pilot_joint_count=int(active.sum()),
        most_exceeded_active=np.where(active.numpy())[0][np.argsort(-outside.numpy().mean(0))[:5]].tolist(),
        raw_state_nonfinite=int((~torch.isfinite(pre)).sum()),padded_state_max_abs=float(pre[:,77:].abs().max()))


if __name__=='__main__':
    torch.set_num_threads(1)
    D.mkdir(exist_ok=True,parents=True)
    manifest=list(csv.DictReader(open('out/anchor-check/manifest.csv')))
    assert {name:sum(r['split']==name for r in manifest) for name in ['train','dev','test']}==dict(train=802,dev=49,test=49)
    out=dict(pilot=pilot(manifest),transfer=old(),pilot96=pilot96(manifest))
    print(json.dumps(out),flush=True)
    out['train']=distribution(manifest)
    print(out['train'],flush=True)
    tmp=D/'baseline.tmp'
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    tmp.replace(D/'baseline.json')


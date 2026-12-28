"""Time-matched public input drift for model-only previews. Offline measurements only."""
import ast,sys
import numpy as np
import torch
from pathlib import Path
from generalist_audit import BASE,D,require,read,write,digest
from generalist_audit_draws import CACHE,unpack
from generalist_audit_v2 import npz
from ground_data import load,velocity
from geometry import fk

TICKS=np.arange(4,351,4)
GROUPS={'driven_wheels':[1,2,3,4],'passive_wheels':list(range(6,46)),'leg':[0,5,46,47,48],
        'head':[49,52],'left_arm':[50,53,55,57,59,61,63],'right_arm':[51,54,56,58,60,62,64],
        'jaw':[65,69],'left_wrist':[77,78,79],'right_wrist':[80,81,82],
        'previous_base':[83,84,85],'integrated_base':[86,87,88],
        'left_tracking':[89,90,91],'right_tracking':[92,93,94]}
FIELDS=['left_x','left_y','left_z','right_x','right_y','right_z','vx','vy','yaw_rate','base_x','base_y','base_yaw',
        'left_error_x','left_error_y','left_error_z','right_error_x','right_error_y','right_error_z']
SCHEMA=Path('ecm2027_sim_track/robofinals/distributed/chamber_schema.py')
NAMES=list(ast.literal_eval(next(s.split('=',1)[1] for s in SCHEMA.read_text().splitlines() if s.startswith('JOINT_NAMES ='))))+FIELDS
WINDOWS={'early':(TICKS<=160),'contact':(TICKS>160),'combined':(TICKS<=350)}
def measure(q,a):
    assert q.shape==(len(TICKS),77) and a.shape==(350,20)
    wrist=fk(torch.from_numpy(q))[:,0,:,:3,3].numpy().reshape(len(q),6)
    v=velocity(a).astype(float)
    yaw=np.r_[0.,np.cumsum(v[:,2])/50]
    u=yaw[:-1]+.375*v[:,2]/50
    x=np.r_[0.,np.cumsum(np.cos(u)*v[:,0]-np.sin(u)*v[:,1])/50]
    y=np.r_[0.,np.cumsum(np.sin(u)*v[:,0]+np.cos(u)*v[:,1])/50]
    odom=np.c_[x[TICKS],y[TICKS],yaw[TICKS]]
    # Last accepted target minus the measured wrist, in robot coordinates.
    gap=a[TICKS-1][:,[0,1,2,7,8,9]]-wrist
    return np.column_stack((q,wrist,v[TICKS-1],odom,gap))

def matched():
    cache=D/'drift-reference.npz'
    if cache.exists():
        with np.load(cache) as f:return f['reference']
    rows=read(BASE/'night-generalist-approach/train/index.json')['episodes']
    assert len(rows)==131 and len(set(r['episode'] for r in rows))==131
    reference=[]
    for r in rows:
        assert r['split']=='train'
        i=int(r['episode'])
        _,a,q=load(i)
        assert not q[0].any() and digest(a)==r['action_hash']
        reference.append(measure(q[TICKS],a[:350]))
    ref=np.stack(reference)
    assert ref.shape==(131,87,95)
    np.savez(cache,reference=ref,episodes=[r['episode'] for r in rows])
    return ref

def models(tag):
    jid=(BASE/tag/'job.id').read_text().strip()
    report=read(D/f'{tag}-{jid}.json')
    rows=[]
    for row in report['rows']:
        assert row['source_reviewed']
        folder=Path(row['folder'])
        z=npz(folder,'robot')
        a=npz(folder,'trace')['cmd']
        assert a.shape[0]>=350 and not z['q'][0].any()
        idx=np.searchsorted(z['tick'],TICKS)
        assert np.array_equal(z['tick'][idx],TICKS)
        values=measure(z['q'][idx],a[:350])
        assert np.max(abs(values[:,83:86]-z['prev'][idx,16:19]))<1.e-6
        rows.append((dict(run=jid,index=row['index'],scene=row['scene'],name=row['variant']),values))
    return rows


def rounded(x):
    return np.asarray(x,dtype=float).round(6).tolist()

def compare(ref,rows):
    ids=[i for i,_ in rows]
    obs=np.stack([x for _,x in rows])
    med=np.median(ref,axis=0)
    ref_mean=ref.mean(0)
    sd=ref.std(0,ddof=1)
    # Scales are for descriptive normalization only. Floors avoid inflating almost
    # static joint noise. Signed offsets remain in original units in the report.
    floor=np.full(95,.02)
    floor[77:83]=.01
    floor[89:]=.01
    scale=np.maximum(sd,floor)
    q05,q95=np.quantile(ref,[.05,.95],axis=0)
    groups={}
    for label,mask in WINDOWS.items():
        group={}
        rel=obs[:,mask]-ref_mean[None,mask]
        mean=rel.mean(1)
        stdres=rel/scale[None,mask]
        refstd=(ref[:,mask]-ref_mean[None,mask])/scale[None,mask]
        excessive=np.abs(stdres)>2
        large=np.abs(refstd)>2
        low=obs[:,mask]<q05[None,mask]
        high=obs[:,mask]>q95[None,mask]
        for key,channels in GROUPS.items():
            part=stdres[:,:,channels]
            z=part.mean(1)
            size=np.linalg.norm(z,axis=1)
            avg=np.linalg.norm(z.mean(0))
            top=np.argmax(abs(z.mean(0)))
            group[key]=dict(channel=[NAMES[c] for c in channels],
                signed_mean=rounded(mean[:,channels].mean(0)),abs_mean=rounded(abs(mean[:,channels]).mean(0)),
                median_across_runs=rounded(np.median(mean[:,channels],axis=0)),
                positive_runs=(mean[:,channels]>0).sum(0).tolist(),
                signed_standardized=rounded(z.mean(0)),dominant=NAMES[channels[top]],
                consistency=round(float(avg/size.mean()),4) if size.mean()>1.e-8 else None,
                rms=round(float(np.sqrt(np.mean(part**2))),4),
                reference_rms=round(float(np.sqrt(np.mean(refstd[:,:,channels]**2))),4),
                live_large=round(float(excessive[:,:,channels].mean()),4),
                train_large=round(float(large[:,:,channels].mean()),4),
                low_fraction=round(float(low[:,:,channels].mean()),4),
                high_fraction=round(float(high[:,:,channels].mean()),4))
        groups[label]=group
    # Synchronized endpoints in the original units. End of window 350 is the
    # query at 348, since none of the four-step controllers replan at 350.
    ends={}
    for t in [4,20,40,80,120,160,216,280,348]:
        j=list(TICKS).index(t)
        ends[str(t)]=dict(reference_mean=rounded(ref_mean[j]),reference_median=rounded(med[j]),
            reference_q05=rounded(q05[j]),reference_q95=rounded(q95[j]),observed=rounded(obs[:,j]))
    individual=[]
    for i,row in enumerate(ids):
        item=dict(**row)
        for label,mask in WINDOWS.items():
            means=(obs[i,mask]-ref_mean[mask]).mean(0)
            item[label]={key:rounded(means[ix]) for key,ix in GROUPS.items()}
        individual.append(item)
    return dict(n=len(rows),groups=groups,individual=individual,endpoints=ends)

def panel():
    torch.set_num_threads(1)
    ref=matched()
    a=models('night-generalist-live-a')+models('night-generalist-live-b')
    b=[]
    for lane in sorted(BASE.glob('night-generalist-trial-*')):
        if not (lane/'job.id').exists():continue
        job=(lane/'job.id').read_text().strip()
        if (D/f'{lane.name}-{job}.json').exists():b+=models(lane.name)
    groups={'v1':a}
    if b:
        groups['v2']=b
        # Same training seed, passive ablation status and scene where possible.
        names={'delta-2519':'native16-dit-future-2519','delta-7193':'native16-dit-future-7193'}
        pair=[(u,v) for u in a for v in b if u[0]['name']==names.get(v[0]['name']) and
              u[0]['scene']==v[0]['scene']]
        if pair:
            groups['paired_abs']=[u for u,v in pair]
            groups['paired_delta']=[v for u,v in pair]
        for meta,x in b:groups[meta['name']]=groups.get(meta['name'],[])+[(meta,x)]
    result={k:compare(ref,v) for k,v in groups.items()}
    write('drift.json',dict(coordinates=NAMES,reference=131,groups=result,
       scope='Mean signed deviation from same-tick training means. Recorded coordinates, not control corrections. One physical start per scene and variant. No sealed recordings. Base displacement is command-integrated for both domains.'))
    lines=['# Measured input drift','',
        'The reference is 131 training trajectories with an exact all-zero reset. The comparison uses only audited trials and observes both datasets at the same 50 Hz control clock, every fourth tick. The early window covers actions through tick 160. The second covers ticks 164 to 348, the last policy observation before action 350. Combined values cover ticks 4 to 348. Tick zero is identical.','',
        'A signed difference is the trial value minus the mean across reference episodes at the same tick. Values are averaged over the indicated time window, then over trials. Each trial has equal weight. The base pose is integrated independently from body commands in both sets. Angular wheel readings use the values exposed to the network, including accumulated rotations. Endpoint differences are relative to the same-tick mean, in the base frame for wrists and the reset frame for the base. These are changes of observations and commands, not measured physical base travel. Wrist poses come from public measured joints. Jaw measurements are joint positions, and intended movement can itself cause a difference. The tracking difference is previous target minus measured wrist.','',
        'The standardized magnitude is the root mean square of individual deviations divided by the per-tick training standard deviation. A 0.02-unit floor is applied, except for wrist and target differences where it is 0.010 m. The large-deviation percentage is the share of scalar observations more than two such standard deviations away. Direction consistency measures the magnitude of the average per-trial standardized bias divided by the average magnitude of each trial bias. One trial alone gives no replication.','',
        'There are two distinct scene seeds, so rows from a shared start are correlated. Timing, placement and policy errors can all produce drift. A large effect alone does not identify its cause or demonstrate that noise augmentation would help.','']
    for name,r in result.items():
        if name not in ('v1','v2','paired_abs','paired_delta'):continue
        count=r['n']
        lines += [f"## {name} · {count} " + ('preview' if count==1 else 'previews'),'',
          '| Tick | Left wrist XYZ, mm | Right wrist XYZ, mm | Base XY, m | Base yaw, degrees |',
          '| ---: | --- | --- | --- | ---: |']
        for t in ('40','80','160','216','280','348'):
            d=r['endpoints'][t]
            offset=np.asarray(d['observed']).mean(0)-d['reference_mean']
            vec=lambda u,places:', '.join(f'{v:+.{places}f}' for v in u)
            lines.append(f"| {t} | {vec(offset[77:80]*1000,1)} | {vec(offset[80:83]*1000,1)} | {vec(offset[86:88],3)} | {np.rad2deg(offset[88]):+.1f} |")
        lines += ['',
          '| Window | Group | Signed mean or strongest coordinate | Standardized magnitude | Large drift | Training comparison | Direction consistency |',
          '| --- | --- | --- | ---: | ---: | ---: | ---: |']
        for window,fields in r['groups'].items():
            if window=='combined':continue
            clock='4–160' if window=='early' else '164–348'
            for k,v in fields.items():
                dim=len(v['channel'])
                unit='rad'
                scale=1
                indices=range(dim)
                if k.endswith(('tracking','wrist')):unit='mm';scale=1000
                if k=='integrated_base':unit='m, m, rad'
                if k=='previous_base':unit='m/s, m/s, rad/s'
                if dim>4:indices=[v['channel'].index(v['dominant'])]
                field=', '.join([f"{v['signed_mean'][j]*scale:+.3f}" for j in indices])
                if dim>4:field=v['dominant']+' '+field
                consistency='—' if r['n']==1 or v['consistency']==None else str(v['consistency'])
                lines.append(f"| {clock} | {k.replace('_',' ')} | {field} {unit} | {v['rms']:.2f} | {v['live_large']*100:.1f}% | {v['train_large']*100:.1f}% | {consistency} |")
        lines.append('')
    p=D/'drift.md'
    tmp=p.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(p)
    print({k:r['n'] for k,r in result.items()})
if __name__=='__main__':panel()


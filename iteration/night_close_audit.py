"""Independent CPU audit of real post-install sensor prefixes and closing approaches.

Physical validation uses saved evaluator measurements only after a run. The
offline prefix cross-check cannot authorize live control by score or stage.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import numpy as np
import torch

from geometry import fk
from ground_data import load,record,velocity

ROOT=Path('out/recheck')
OUT=ROOT/'night-close'
P=ROOT/'intent-close'
FIT=json.loads((P/'intent.json').read_text())
torch.set_num_threads(1)


def read(f):
    return json.loads(f.read_text())


def first_run(mask,n=3):
    indices=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n),'valid')>=n)
    return int(indices[0]) if len(indices) else None


def approach(item):
    ep,dev,j,images=item
    assert record(ep)['split']==('dev' if dev else 'train')
    _,a,q=load(ep)
    assert a[j-1,15]<0 and a[j,15]>0
    start=len(a)-200
    h=fk(torch.as_tensor(q[j:]))[:,0].numpy()
    tip=h[:,:,:3,3]-.21*h[:,:,:3,0]
    # Same weak left-hand terminal event as intent_close_fit. Also
    # retain the full dev denominator, including noncanonical endings.
    l=start+52
    if j>l:
        return dict(episode=ep,dev=dev,paired=False,expert=False)
    i=l+int(np.argmin(tip[l-j:l-j+84,0,2]))
    dt=i-j
    k=dt+np.array([-45,-32,-24,-16,-8,0,12,24,36])
    if k[0]<0:
        return dict(episode=ep,dev=dev,paired=False,expert=False)
    y=tip[k]
    z=y[:,0,2]
    transition=float(np.abs(images[3].astype(float)-images[5]).mean())
    still=float(np.abs(images[5].astype(float)-images[6]).mean())
    family=bool((a[i-32:i+25,14:16]>0).all() and z[1]-z[5]>.10 and z[8]-z[5]>.085
            and .90<z[5]<1.32 and y[1:6,1,2].min()>z[5]+.12
            and np.linalg.norm(velocity(a[i-24:i+12]),axis=-1).mean()<.14
            and transition>8 and still<transition and y[1,0,1]-y[5,0,1]>.06
            and abs(y[1,0,0]-y[5,0,0])<.10)
    # Command proxy only. No claim that it equals world-frame motion.
    # Commands in the demonstration tables are sampled at 30 Hz, while
    # the project's legacy wheel integral uses 20 ms per recorded command.
    v=velocity(a[j:i]).astype(float)
    yaw=np.r_[0.,np.cumsum(v[:,2])*.02]
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    d=np.c_[c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]]*.02
    xy=np.vstack((np.zeros(2),np.cumsum(d,axis=0)))
    moving=first_run(np.linalg.norm(v,axis=1)>.14)
    clear=first_run(tip[:dt,1,2]>tip[0,1,2]+.15)
    return dict(episode=ep,dev=dev,paired=True,expert=family,
        release=j,press=i,interval_frames=dt,
        turn_deg=float(np.degrees(yaw[-1])),turn_before_sweep_deg=float(np.degrees(yaw[dt-45])),
        travel=float(np.linalg.norm(xy[-1])),relative=xy[-1].tolist(),
        right_tip_at_press=float(tip[dt,1,2]),left_tip_at_press=float(tip[dt,0,2]),
        right_tip_before_sweep=float(tip[dt-45,1,2]),
        release_right_tip=float(tip[0,1,2]),first_motion=moving,
        first_clear=clear,clear_before_motion=bool(moving is not None and clear is not None and clear<=moving),
        closed_grip=bool((a[i-32:i+25,14:16]<0).any()))


def summarize(rows):
    def quant(k):
        return np.quantile([r[k] for r in rows],[.1,.5,.9],axis=0).round(4).tolist() if rows else []
    return dict(n=len(rows),turned_right_45=sum(r['turn_deg']<-45 for r in rows),
                before_sweep_45=sum(r['turn_before_sweep_deg']<-45 for r in rows),
                travel_over_40cm=sum(r['travel']>.40 for r in rows),
                actively_gripped=sum(r['closed_grip'] for r in rows),
                clear_before_motion=sum(r['clear_before_motion'] for r in rows),
                p10_median_p90={k:quant(k) for k in ('interval_frames','turn_deg','turn_before_sweep_deg',
                    'travel','relative','right_tip_before_sweep','release_right_tip',
                    'right_tip_at_press','left_tip_at_press')})


def demo():
    targets={int(r['ep']):(bool(r['dev']),int(r['j'])) for r in torch.load(
        ROOT/'frontier-late/geometry-windows.pt',mmap=True,weights_only=True,map_location='cpu')}
    items=[]
    for p in sorted((ROOT/'lid').glob('??.npz')):
        with np.load(p) as d:
            for ep,dev,im in zip(d['episode'],d['dev'],d['im']):
                if dev or int(ep) in FIT['episodes']:
                    flag,j=targets[int(ep)]
                    assert flag==bool(dev)
                    items.append((int(ep),flag,j,im))
    assert len(items)==110 and len(set(x[0] for x in items))==110
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(approach,items))
    train=[x for x in rows if not x['dev']]
    dev=[x for x in rows if x['dev'] and x['paired']]
    assert len(train)==66 and all(r['expert'] for r in train)
    assert set(r['episode'] for r in train).isdisjoint(r['episode'] for r in dev)
    result=dict(train_selected=summarize(train),development_total=44,dev_paired=summarize(dev),
                dev_same_family=summarize([x for x in dev if x['expert']]),rows=rows)
    print('command proxy',json.dumps({k:v for k,v in result.items() if k!='rows'}))
    (OUT/'approaches.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def gate(folder):
    r=read(folder/'summary.json')
    cut=r['exit_tick']+64 if r['exit_tick'] is not None else r['steps']
    released=r['release']
    a=np.load(folder/'trace.npz')['cmd'][:cut]
    meter={v[0]:v for v in (json.loads(s) for s in (folder/'measurements.jsonl').read_text().splitlines())}
    history={s['tick']:s for s in read(folder/'control.json') if s['tick']<cut}
    assert len(a)==cut and cut%4==0 and len(history)>51//4
    assert set(range(cut-50,cut+1)).issubset(meter)
    pre=[meter[t] for t in range(cut-50,cut+1)]
    real_lift=bool(r['valid_prefix'] and all(meter[t][5]>.08 for t in range(r['cut']-23,r['cut']+25)))
    release_ok=bool(released and r['release_reason']=='supported' and r['unloaded'] and r['exit_tick']
        and released<r['unloaded']<r['exit_tick']<=cut-51
        and all(1.<history[t]['grip']<1.665 for t in (released-4,released))
        and (a[r['meter_start']:released,15]<0).all() and (a[released:,15]>0).all())
    clear=bool(release_ok and all(abs(s['grip'])<.45 and
          s['tip'][2]-history[released]['tip'][2]>=.08 for t,s in history.items() if t>=cut-52))
    idle=bool((a[-52:,14:16]>0).all() and (a[-52:,16:]==0.).all())
    seated=bool(all(v[7] and v[6]<=.05 for v in pre))
    open_lid=bool(all(v[4] for v in pre))
    qualified=bool(real_lift and release_ok and clear and idle and seated and open_lid)
    return dict(source=str(folder),scene=r['scene'],cut=cut,sha256=sha256(a.tobytes()).hexdigest(),
                cut_open_ratio=round(meter[cut][2],5),prior_stage4=bool(meter[cut][8]),
                prior_stage5=bool(meter[cut][9]),highest_distance_in_window_mm=round(1000*max(v[6] for v in pre),2),
                real_lift=real_lift,supported_release=release_ok,open_jaw_clear=clear,
                stopped=idle,stable_for_51=seated,lid_open_for_51=open_lid,
                qualified_for_assisted_replay=qualified,
                qualified_for_official_closure=bool(qualified and meter[cut][9]))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fixtures=[gate(p.parent) for p in sorted((ROOT/'evening/install/93712').glob('*/summary.json'))]
    assert len(fixtures)==6 and [i for i,x in enumerate(fixtures) if x['qualified_for_assisted_replay']]==[0,2,4]
    assert not any(x['qualified_for_official_closure'] for x in fixtures)
    print('qualified',[(x['source'],x['cut'],x['cut_open_ratio']) for x in fixtures if x['qualified_for_assisted_replay']])
    (OUT/'handoffs.json').write_text(json.dumps(fixtures,indent=2,allow_nan=False)+'\n')
    demo()


if __name__=='__main__':
    main()

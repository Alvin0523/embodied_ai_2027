"""Build a restart-independent observation bank and measure held-out +X detection."""
from collections import Counter
from pathlib import Path
import json,hashlib,sys
import numpy as np
from confirm_watch import atomic
from generalist_report import O
from feedback_contact_features import row,describe
H=Path('out/recheck/hybrid')
OUT=Path('out/recheck/field/near-diagnostic-v1')
def read(p):return json.loads(p.read_text())
def collect(d):
    s=read(d/'summary.json')
    if any(s[k]for k in ('assisted','unsupported','premature')):return 'sequence flag'
    h=read(d/'handoff.json')
    take=[v['tick']for v in h['wiped']if v['phase']=='dwell']
    if not take:return 'no dwell'
    b=take[0]
    if b%4 or not s.get('verified_sponge'):return 'unverified'
    free=[v['tick']for v in h['wiped']if v['phase']=='settle'and v['tick']<b]
    if not free:return 'no observed unload'
    origin=np.array((h['seat_reference']or{}).get('center',[]))
    if origin.shape!=(3,):return 'missing registered center'
    ticks=[free[-1],*range(b-12,b+37,4)]
    lookup={a['tick']:a for a in h['gate']}
    if any(t not in lookup for t in ticks):return 'incomplete'
    with np.load(d/'robot.npz',allow_pickle=False)as z:
        q,pos,quat,g=(z[k]for k in ('q','p','r','g'))
    window=[]
    for t in ticks:
        i=t//4
        a=lookup[t]
        if i>=len(q)or abs(g[i,1]-a['angle'])>.0002:return 'unsynced'
        v=row(t,origin,pos[i,1],quat[i,1],q[i],a)
        if v is None:return 'visual veto'
        window.append(v)
    inputs=describe(window)
    label='4b_wipe_wall_x_pos'
    event=s['events'].get(label)
    if event is not None and 50*event<b-36:return 'prior credit'
    score=int(event is not None and 50*event<=b+60)
    assert (s['points'][label] is True)==(event is not None)
    return dict(job=int(d.parent.name),index=int(d.name),scene=s['scene'],time=b,profile=d.parents[1].name,
          exposure=ticks,window=np.array(window).tolist(),x=inputs,credit=score,sim_time_s=event)

def bank():
    OUT.mkdir(parents=True,exist_ok=True)
    data=[];ignore=Counter()
    for p in sorted(H.glob('*/*/*/summary.json')):
        d=p.parent
        if not d.parent.name.isdigit()or int(d.parent.name)<101104:continue
        f=OUT/f'{d.parent.name}_{d.name}.json'
        if f.exists():a=read(f)
        else:
            a=collect(d)
            atomic(f,json.dumps(a,sort_keys=True))
        if isinstance(a,str):ignore[a]+=1
        else:data.append(a)
    print('included',len(data),'skipped',dict(ignore))
    return sorted(data,key=lambda r:(r['job'],r['index']))
def fit(x,y,train):
    data=x[train]
    mean=data.mean(0);std=np.maximum(data.std(0),1.e-5)
    z=np.clip((x-mean)/std,-3,3)
    z=np.column_stack((np.ones(len(z)),z))
    X=z[train]
    decay=np.eye(X.shape[-1])*6.
    decay[0,0]=0.
    w=np.linalg.solve(X.T@X+decay,X.T@y[train])
    return z@w
def result(y,p):
    hit=y>0
    miss=~hit
    recover=p<.5
    return (int((miss&recover).sum()),int(miss.sum()),int((hit&recover).sum()),int(hit.sum()))
def main():
    data=bank()
    scene=np.array([a['scene']for a in data])
    y=np.array([a['credit']for a in data])
    fixed=np.array([a['job']<101426 for a in data])
    observed=~fixed
    print('fit',sum(fixed),'later',sum(observed))
    names=list(data[0]['x'])
    rows=[]
    basic=['free_heading','support_heading','support_shaft_x','support_shaft_y']
    image=['support_grip','support_mark_u','support_mark_v','support_mark_area','change_grip',
           'change_mark_u','change_mark_v','change_mark_area','image_motion']
    pos=['support_tip_x','support_tip_y','support_tip_z','change_tip_x','support_drift']
    controls={'Heading':basic,'Wrist':image,'Position':pos,'Combined':basic+image+pos}
    for label,keys in controls.items():
        x=np.array([[a['x'][k]for k in keys]for a in data])
        scores=np.full(len(y),np.nan)
        for start in np.unique(scene[fixed]):
            target=(scene==start)&fixed
            scores[target]=fit(x,y,fixed&(scene!=start))[target]
        scores[observed]=fit(x,y,fixed)[observed]
        assert np.isfinite(scores).all()
        m,n,u,v=result(y[fixed],scores[fixed])
        b,c,f,g=result(y[observed],scores[observed])
        print(label,m,n,u,v,b,c,f,g)
        rows.append(f'| {label} | {m}/{n} | {u}/{v} | {b}/{c} | {f}/{g} |')
        for a,s in zip(data,scores):a.setdefault('estimated',{})[label]=float(s)
    output=['# Near-wall contact bank','',
        f"{len(data)} observed approaches with fresh and aligned wrist samples. {sum(fixed)} before the locked participant trial and {sum(observed)} later.",
        '','The first split holds out all runs with the same starting scene. Later jobs are checked with weights fixed on earlier runs. Repeated starts can appear across the two periods. The regression uses measurements through 36 ticks after the first dwell begins. A credit through 60 ticks is the target. No score enters the features.',
        '','| Input | Misses flagged | Credits falsely flagged | Later misses flagged | Later credits falsely flagged |','|---|---:|---:|---:|---:|',*rows,
        '','These are offline diagnostics. A false flag could change a successful trajectory. The recorded windows cannot restore physical contact or servo state. No runtime action is issued by this report.','']
    atomic(O/'GalBot-contact-bank.md','\n'.join(output))
    atomic(OUT/'assessment.json',json.dumps(data,indent=1))
if __name__=='__main__':main()

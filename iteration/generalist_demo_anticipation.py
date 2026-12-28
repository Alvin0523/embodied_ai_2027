"""Pre-event prediction timing, stable-window errors and terminal gripper sign.

Only offline, previously saved devplus forecasts are used. An event query
uses observations ending four ticks before the expert sign change. It never
observes the response to that change. The full 16-step prediction is scored.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from generalist_demo_devplus import ROOT,reference,blocks,require,read,sha,signature
from generalist_demo_labels import PHASES
from generalist_demo_segments import load,save,atomic,csv_report,mean


def rate(mask):
    return float(mask.mean()) if len(mask) else None


def evaluate(data,code):
    detail=[]
    stable=[]
    h15={}
    step=np.arange(16)
    for k,side in ((21,'left'),(22,'right')):
        actual=data['target'][:,:,k]>0
        pred=code[:,:,k]>0
        before=data['prior'][:,k]>0
        valid=data['ix']>0
        prior=np.column_stack((before,pred[:,:-1]))
        changes=(pred!=prior)
        grid=(data['ix']%4==0)&valid
        h15[side]=dict(all=rate(pred[:,15]==actual[:,15]),
                       original=rate((pred[:,15]==actual[:,15])[data['kind']==0]),
                       grid=rate((pred[:,15]==actual[:,15])[grid]))
        candidates=np.flatnonzero(actual[:,3]!=actual[:,4])
        require(len(candidates)==(4 if side=='left' else 686),'Unexpected event sample')
        # A clean event has one true transition in the whole 16-step forecast
        # and no change from the prior accepted command to the first target.
        isolated=(actual[:,:4]==before[:,None]).all(1)&(actual[:,4:]==actual[:,4:5]).all(1)&valid
        for j in candidates:
            direction=bool(actual[j,4])
            match=changes[j]&(pred[j]==direction)
            any_hit=bool(match.any())
            timing=int(np.flatnonzero(match)[0])-4 if any_hit else None
            persistent=match&np.r_[pred[j,1:]==direction,False]
            detail.append(dict(episode=int(data['episode'][j]),tick=int(data['ix'][j])+4,
                    side=side,direction='close' if direction else 'open',isolated=bool(isolated[j]),
                    phase=PHASES[int(data['phase'][j,4])],uncertain=bool(data['uncertain'][j,4]),
                    exact=bool(match[4]),within2=bool(match[2:7].any()),within4=bool(match[:9].any()),
                    sustained2_within4=bool(persistent[:9].any()),matched=any_hit,
                    first_lag=timing,late_only=any_hit and timing>4,never=not any_hit,
                    h15=bool(pred[j,15]==actual[j,15]),wrong_way=bool((changes[j]&~match).any()),
                    first_within2=bool(any_hit and abs(timing)<=2)))
        for want_closed in (False,True):
            # Chunks start on the four-tick query grid, so no two chunks
            # from one episode overlap. Condition on the previous sign too.
            flat=grid&(before==want_closed)&(actual[:,:4]==want_closed).all(1)
            for label,u in [('four',flat),('sixteen',flat&(actual==want_closed).all(1))]:
                false=changes[u,:4]&(pred[u,:4]!=want_closed)
                require(np.array_equal(false.any(1),(pred[u,:4]!=want_closed).any(1)),'False transition discrepancy')
                stable.append(dict(side=side,wrong='open' if want_closed else 'close',stable=label,
                   chunks=int(u.sum()),episodes=int(len(np.unique(data['episode'][u]))),
                   affected_chunks=int(false.any(1).sum()),wrong_changes=int(false.sum()),
                   affected_fraction=rate(false.any(1)),wrong_changes_per_chunk=float(false.sum()/u.sum()) if u.any() else None,
                   h15=rate(pred[u,15]==actual[u,15])))
    output=[]
    for side in ('left','right'):
        for direction in ('open','close'):
            items=[x for x in detail if x['side']==side and x['direction']==direction]
            for name in ('all','isolated',*PHASES):
                selected=[x for x in items if name=='all' or (x['isolated'] and name in ('isolated',x['phase']))]
                if not selected:continue
                matches=[x['first_lag'] for x in selected if x['matched']]
                counts={key:sum(x[key] for x in selected) for key in
                  ('exact','within2','within4','sustained2_within4','late_only','never','matched','wrong_way','h15','first_within2')}
                require(counts['within4']+counts['late_only']+counts['never']==len(selected),'Outcome accounting')
                output.append(dict(side=side,direction=direction,sample=name,events=len(selected),
                    episodes=len(set(x['episode'] for x in selected)),median_first_lag=float(np.median(matches)) if matches else None,
                    **counts))
    return dict(onsets=output,stable=stable,h15=h15),detail


def test(data):
    truth=data['target']
    perfect,_=evaluate(data,truth)
    ref=next(x for x in perfect['onsets'] if x['side']=='right' and x['sample']=='isolated' and x['direction']=='close')
    require(ref['exact']==ref['events'] and ref['h15']==ref['events'],'Perfect events')
    require(all(x['wrong_changes']==0 for x in perfect['stable']),'Perfect stable signs')
    for lag in (2,4,7,20):
        delayed=truth.copy()
        if lag<16:delayed[:,lag:,22]=truth[:,:-lag,22]
        delayed[:,:lag,22]=data['prior'][:,22:23]
        audit,_=evaluate(data,delayed)
        for r in audit['onsets']:
            if r['side']!='right' or r['sample']!='isolated':continue
            n=r['events']
            require(r['within2']==n*(lag<=2) and r['within4']==n*(lag<=4) and
                    r['late_only']==n*(lag==7) and r['never']==n*(lag==20),'Delayed timing')
    bad=truth.copy()
    bad[:,1,22]*=-1
    audit,_=evaluate(data,bad)
    for row in audit['stable']:
        if row['side']=='right':require(row['wrong_changes']==row['chunks'],'False switch count')
    print('PASS exact, two/four/seven ticks delayed, absent switches, stable-window inversions',flush=True)


def markdown(records):
    lines=['# Right gripper timing on unrefreshed observations','',
        'Each query uses observations ending four ticks before the reference change. Every isolated event has a stable sign from the preceding command through offset 3 and the new sign through offset 15. Both timing tolerances include the endpoint. A hit requires a predicted change in the right direction, using the prior demonstration command only as the preceding sign at offset zero. Late means the first matching change occurs five to eleven ticks after the reference change. Absent means no matching change in the forecast. Endpoint agreement compares signs at offset 15, eleven ticks after the event. These forecasts extend beyond the four commands ordinarily issued.','',
        '| Model | Change | Events | Exact | ±2 | ±4 | ±4 held ≥2 | Late | Absent | End sign % |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,z in records.items():
        for x in z['onsets']:
            if x['side']!='right' or x['sample']!='isolated':continue
            cells=[z['name'],x['direction']]+[str(x[k]) for k in ('events','exact','within2','within4','sustained2_within4','late_only','never')]+[f"{100*x['h15']/x['events']:.1f}"]
            lines.append('| '+' | '.join(cells)+' |')
    lines+=['','## False commands on stable four-tick windows','',
        'Each window is reset-aligned, has a known preceding sign, and has no target change for the four commands. False closes use open references and false releases use closed references. The per-100 rate counts multiple false changes in a single chunk. Each chunk counts once for the affected-window count. The last column uses all 11,495 queries.','',
        '| Model | Wrong action | Stable windows | Affected windows | Changes per 100 | All end signs correct % |',
        '|---|---|---:|---:|---:|---:|']
    for key,z in records.items():
        for x in z['stable']:
            if x['side']!='right' or x['stable']!='four':continue
            lines.append(f"| {z['name']} | {x['wrong']} | {x['chunks']} | {x['affected_chunks']} | {100*x['wrong_changes_per_chunk']:.2f} | {100*z['h15']['right']['all']:.1f} |")
    return '\n'.join(lines)+'\n'


def inspect(job,data,q):
    out=ROOT/job.name
    records={}
    for p in sorted(job.glob('*/predictions.npz')):
        src=p.parent/'summary.json'
        if not src.exists():continue
        meta=read(src)
        require(meta['study']=='devplus' and meta['signature']==signature(q)
                and meta['predictions_sha256']==sha(p),'Prediction source')
        key=p.parent.name
        z,detail=evaluate(data,load(p,data))
        records[key]=dict(name=meta['name'],**z)
        atomic(out/key/'anticipation-events.csv',csv_report(detail))
        atomic(out/key/'anticipation.csv',csv_report(z['onsets']))
        atomic(out/key/'stable.csv',csv_report(z['stable']))
    require(records,'No complete predictions')
    save(out/'anticipation.json',records)
    atomic(out/'anticipation.md',markdown(records))
    print(out/'anticipation.md',len(records),'complete',flush=True)
    return records


def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    groups,q=blocks(complete=True)
    data,_=reference(groups,q)
    if args.check:test(data)
    for root in args.job:inspect(root,data,q)


if __name__=='__main__':
    main()


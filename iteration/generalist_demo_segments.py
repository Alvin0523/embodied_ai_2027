"""CPU audit of saved whole-policy predictions. No model or controller is run.

Run from project root with --check, a predictions.npz, a trial directory,
or a job directory containing trial subdirectories. Inputs must contain the
entire 49-episode development set and all expected cache indices.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import io
import json
import os
import tempfile

import numpy as np
import torch
from generalist_demo_labels import PHASES,OUT,build,require
from generalist_codec import decode


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(value)
    tmp.replace(path)


def save(path,data):
    atomic(path,json.dumps(data,indent=2,allow_nan=False)+'\n')


def validate(source,expected):
    n=len(expected['ix'])
    require(all(k in source for k in ('ix','episode','target','code')),'Missing prediction arrays')
    for k in ('ix','episode'):
        v=source[k]
        require(v.shape==(n,) and np.issubdtype(v.dtype,np.integer),'Expected complete integer '+k)
    order=np.lexsort((source['ix'],source['episode']))
    for k in ('ix','episode'):
        require(np.array_equal(expected[k],source[k][order]),'Wrong split, duplicate or missing '+k)
    for k in ('target','code'):
        v=source[k]
        require(v.shape==(n,16,24) and v.dtype.kind=='f' and np.isfinite(v).all(),'Bad shape or values '+k)
    require(np.allclose(source['target'][order],expected['target'],rtol=0,atol=2.e-6),
            'Saved target does not match dev source absolute6 at episode/ix')
    return source['code'][order].astype('f')


def load(path,expected):
    with np.load(path,allow_pickle=False) as z:
        return validate({k:z[k] for k in ('ix','episode','code','target')},expected)


def norm(x):
    return np.linalg.norm(x,axis=-1)


def rotations(code):
    # Evaluate exactly the rotation convention used by this flow decoder.
    # Rotation is independent of quaternion sign.
    q=decode(torch.as_tensor(code)).numpy()[...,:14].reshape(*code.shape[:-1],2,7)[...,3:].astype(float)
    return q/np.maximum(1.e-12,norm(q)[...,None])


def features(data,code):
    target=data['target']
    ep,ix=data['episode'],data['ix']
    shape=code.shape[:2]
    h=np.broadcast_to(np.arange(16),shape)
    ix2=np.broadcast_to(ix[:,None],shape)
    prior=data['prior'][:,None]
    t=ix2+h
    m=dict(ep=np.broadcast_to(ep[:,None],shape),lead=h,t=t,has_prior=ix2>0,
           phase=data['phase'],uncertain=data['uncertain'],retry=data['retry'],first_wipe=data['first_wipe'])
    err=code-target
    q,r=rotations(code),rotations(target)
    angle=np.degrees(2*np.arccos(np.clip(np.abs(np.sum(q*r,axis=-1)),0.,1.)))
    angle[angle<1.e-5]=0.
    for i,name in enumerate(('left','right')):
        pose=slice(3*i,3*i+3)
        close=code[...,21+i]>0
        truth=target[...,21+i]>0
        before=prior[...,21+i]>0
        actual_prev=np.concatenate([before,truth[:,:-1]],axis=1)
        model_prev=np.concatenate([before,close[:,:-1]],axis=1)
        mpos=data['measured_xyz'][:,None,i]
        mq=data['measured_quat'][:,None,i]
        jaw=data['jaw'][:,None,i]
        jaw_observed=np.broadcast_to((jaw<.25)|(jaw>1.0),shape)
        qdeg=np.degrees(2*np.arccos(np.clip(np.abs(np.sum(mq*r[...,i,:],axis=-1)),0.,1.)))
        fields=dict(mm=1000*norm(err[...,pose]),deg=angle[...,i],target_closed=truth,closed=close,
                    measured_mm=1000*norm(target[...,pose]-mpos),measured_deg=qdeg,
                    measured_jaw_confident=jaw_observed,jaw_persistence_error=((jaw>1.0)!=truth),
                    command_grip_hold_error=(before!=truth),
                    grip_error=close!=truth,true_edge=(t>0)&(actual_prev!=truth),
                    pred_edge=(t>0)&(model_prev!=close),
                    hold_mm=1000*norm(target[...,pose]-prior[...,pose]),
                    predicted_move_mm=1000*norm(code[...,pose]-prior[...,pose]))
        for key,value in fields.items():m[name+'_'+key]=value
    m.update(base_xy=norm(err[...,18:20]),yaw=np.abs(err[...,20]),
             body_error=norm(err[...,18:21]),wheel_null=np.abs(err[...,23]),
             prior_xy_error=norm(target[...,18:20]-prior[...,18:20]),prior_yaw_error=np.abs(target[...,20]-prior[...,20]),
             target_xy=norm(target[...,18:20]),pred_xy=norm(code[...,18:20]),
             yaw_target=np.abs(target[...,20]),yaw_pred=np.abs(code[...,20]))
    return {k:v.ravel() for k,v in m.items()}


def mean(x):
    return float(x.mean()) if len(x) else None


def metrics(m,indices):
    a={k:v[indices] for k,v in m.items()}
    result=dict(rows=len(indices),uncertain_fraction=mean(a['uncertain']))
    if not len(indices):return result
    for side in ('left','right'):
        def get(k):
            return a[side+'_'+k]
        c=get('target_closed')
        pred=get('closed')
        edge=get('true_edge')
        flips=get('pred_edge')
        hit=edge&flips&(pred==c)
        d=get('mm')
        hold=get('hold_mm')
        measured=get('measured_mm')
        strong=get('measured_jaw_confident')
        moved=(hold>5.)&a['has_prior']
        still=(hold<1.)&a['has_prior']
        predicted=get('predicted_move_mm')
        measures=dict(mm=mean(d),p90_mm=float(np.percentile(d,90)),deg=mean(get('deg')),
            grip_error=mean(get('grip_error')),target_closed=mean(c),pred_closed=mean(pred),
            false_close=mean(pred[~c]),miss_close=mean(~pred[c]),
            edges=int(edge.sum()),pred_edges=int(flips.sum()),edge_hits=int(hit.sum()),
            edge_state_error=mean((pred!=c)[edge]),edge_recall=mean(hit[edge]),edge_precision=mean(hit[flips]),
            opening_recall=mean(hit[edge&~c]),closing_recall=mean(hit[edge&c]),
            measured_q_mm=mean(measured),measured_q_deg=mean(get('measured_deg')),
            model_vs_measured_q_mm=mean(d-measured),moving_measured_q_mm=mean(measured[moved]),
            hold_grip_error=mean(get('command_grip_hold_error')[a['has_prior']]),
            measured_jaw_confident_fraction=mean(strong),measured_jaw_error=mean(get('jaw_persistence_error')[strong]),
            model_on_measured_jaw_rows_error=mean(get('grip_error')[strong]),
            hold_baseline_mm=mean(hold[a['has_prior']]),model_vs_hold_mm=mean(d[a['has_prior']]-hold[a['has_prior']]),
            moving_rows=int(moved.sum()),moving_mm=mean(d[moved]),moving_hold_mm=mean(hold[moved]),
            moving_pred_null=mean(predicted[moved]<1.),quiet_rows=int(still.sum()),
            quiet_pred_motion=mean(predicted[still]>5.),quiet_mm=mean(d[still]))
        result.update({side+'_'+k:v for k,v in measures.items()})
    moving=a['target_xy']>.02
    idle=a['target_xy']<.005
    yawing=a['yaw_target']>.02
    result.update(base_xy_error=mean(a['base_xy']),base_yaw_error=mean(a['yaw']),body_error=mean(a['body_error']),
        wheel_null_axis_mae=mean(a['wheel_null']),base_active_rows=int(moving.sum()),
        base_hold_xy_error=mean(a['prior_xy_error'][a['has_prior']]),base_hold_yaw_error=mean(a['prior_yaw_error'][a['has_prior']]),
        base_active_hold_error=mean(a['prior_xy_error'][moving&a['has_prior']]),
        base_active_model_on_hold_rows=mean(a['base_xy'][moving&a['has_prior']]),
        base_active_xy_error=mean(a['base_xy'][moving]),base_active_null_error=mean(a['target_xy'][moving]),
        base_moving_pred_null=mean(a['pred_xy'][moving]<.005),base_idle_rows=int(idle.sum()),
        base_idle_pred_motion=mean(a['pred_xy'][idle]>.02),base_idle_xy_error=mean(a['base_xy'][idle]),
        yaw_active_rows=int(yawing.sum()),yaw_moving_pred_null=mean(a['yaw_pred'][yawing]<.005))
    return result


def summarize(m,indices,detail,label,horizon):
    pooled=metrics(m,indices)
    records=[]
    ids=np.unique(m['ep'][indices])
    for ep in ids:
        rec=metrics(m,indices[m['ep'][indices]==ep])
        records.append(rec)
        detail.append(dict(horizon=horizon,segment=label,episode=int(ep),**rec))
    macro={}
    support={}
    for key in pooled:
        if key=='rows' or key.endswith(('_rows','_edges','_edge_hits')):
            continue
        vals=[x[key] for x in records if x[key] is not None]
        macro[key]=float(np.mean(vals)) if vals else None
        support[key]=len(vals)
    return dict(episodes=len(records),pooled=pooled,macro=macro,macro_episode_support=support)


def evaluate(data,code):
    m=features(data,code)
    trials=[]
    results={}
    for label,horizon in (('4',4),('16',16),('4-grid',4)):
        mask=m['lead']<horizon
        if label=='4-grid':
            mask&=(m['t']-m['lead'])%4==0
        chosen=np.flatnonzero(mask)
        pooled=metrics(m,chosen)
        # Keep the shortest available lead for each absolute target row. The
        # phase boundaries depend on this row, not on the window's first row.
        order=chosen[np.lexsort((m['lead'][chosen],m['t'][chosen],m['ep'][chosen]))]
        unique=order[np.r_[True,(np.diff(m['ep'][order])!=0)|(np.diff(m['t'][order])!=0)]]
        masks={name:m['phase']==j for j,name in enumerate(PHASES)}
        masks.update(retry=m['retry'],first_wipe=m['first_wipe'])
        group={}
        for name,mask in masks.items():
            select=unique[mask[unique]]
            group[name]=summarize(m,select,trials,name,label)
            if name in PHASES:
                stable=select[~m['uncertain'][select]]
                group[name]['interior']=metrics(m,stable)
                group[name]['interior']['episodes']=len(np.unique(m['ep'][stable]))
        require(sum(group[s]['pooled']['rows'] for s in PHASES)==len(unique),'Segment count mismatch')
        results[label]=dict(window_weighted=pooled,unique_rows=len(unique),segments=group)
    return results,trials


def csv_report(rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def markdown(results,name):
    def show(v,scale=1):
        return '—' if v is None else f'{v*scale:.1f}'
    lines=['# Development imitation by task segment','',name,'',
        'These measurements compare predictions with recorded commands under demonstration observations. '
        'They do not establish a successful grasp, wipe, placement, closure or autonomous score. '
        'The six time intervals are retrospective estimates. The retry and first wipe rows overlap them.','']
    for horizon,item in results.items():
        title=('First 4 predicted actions at reset-aligned four-step starts' if horizon=='4-grid'
               else 'First '+horizon+' predicted actions')
        lines+=['## '+title,'',
            '| Segment | Episodes | Rows | Less ambiguous rows | Left mm | Right mm | Right moving mm | Prior hold mm on moving rows | Right edge hits | Right false close % | Moving base error | Idle base moves % |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for segment,g in item['segments'].items():
            p=g['pooled']
            v=g['macro']
            def fmt(key,scale=1):
                return show(v.get(key),scale)
            cells=[segment,str(g['episodes']),str(p['rows']),str(g.get('interior',{}).get('rows','—')),
                   fmt('left_mm'),fmt('right_mm'),fmt('right_moving_mm'),fmt('right_moving_hold_mm'),
                   f"{p.get('right_edge_hits',0)}/{p.get('right_edges',0)}",
                   fmt('right_false_close',100),fmt('base_active_xy_error',1000),fmt('base_idle_pred_motion',100)]
            lines.append('| '+' | '.join(cells)+' |')
        lines+=['','| Segment | Left FK hold mm | Right FK hold mm | Right jaw hold error % | Right jaw model error on same rows % | Previous base speed error |',
                   '|---|---:|---:|---:|---:|---:|']
        for segment,g in item['segments'].items():
            v=g['macro']
            cells=[segment,show(v.get('left_measured_q_mm')),show(v.get('right_measured_q_mm')),
                   show(v.get('right_measured_jaw_error'),100),show(v.get('right_model_on_measured_jaw_rows_error'),100),
                   show(v.get('base_active_hold_error'),1000)]
            lines.append('| '+' | '.join(cells)+' |')
        lines+=['']
    lines+=['Each target row counts once at its shortest available prediction lead. Error means give every contributing episode equal weight. Counts pool distinct target rows. '
            'An edge hit requires the correct change of sign on the exact target frame. Sparse cached times may omit edges at shorter horizons. '
            'Wrist motion means more than 5 mm from the last demonstration command available before the window. The hold baseline uses that command. '
            'Moving base error is planar velocity error in mm/s on rows whose demonstrated speed exceeded 20 mm/s. Idle means under 5 mm/s. '
            'See summary.json for orientation, yaw, both jaws, missing motion, movement under idle commands, and the number of episodes contributing to each mean.','']
    return '\n'.join(lines)


METHODS=[
    'Development imitation only. No simulator outcome is inferred. Uses all development windows with independently verified source targets.',
    'Six disjoint retrospective segments. Approach includes lid motion until the pre-grasp peak wrist height. Part continues through the first sustained release. Pickup ends at a measured rise of 100 mm with a loaded jaw after a sustained post-release close, or a flagged fallback.',
    'Wipe includes subsequent regrips through the last sustained release before the terminal replacement candidate. First wipe is a separate subset through the first release. Replacement ends at the late release proxy. Close means the remaining tail. Durations and kinematics are weak labels, never policy inputs.',
    'Interior excludes ±12 target rows around boundaries, intervals flagged in labels.json and ambiguous regrips during the wipe. A retry is a post-release right closure lasting at most 60 rows followed by an opening and a reclose within 150 rows, with 12 rows of context either side.',
    'window_weighted keeps all predictions for direct reconciliation. Segments count each episode and target time once using the shortest available lead. Episode-macro means exclude episodes with no eligible metric denominator and report that denominator.',
    '4-grid additionally restricts starts to rows divisible by four, matching the replan schedule. It is sparse in the original cache. The extended layout independently reconstructs the union of original and supplementary edge starts from source commands. The edges layout expects supplementary starts alone.',
    'At a window start the reference previous grip is the preceding demonstration command. Inside a window, predicted edges use the preceding model output. Row zero has no edge. Sign convention is positive code = close.',
    'Wrist movement compares against the last command preceding the window, excluding reset. Moving >5 mm, quiet <1 mm. Planar speed active >0.02 m/s and quiet <0.005 m/s, analogously for yaw in rad/s. Null axis refers separately to the fourth wheel residual. Negative model_vs_hold_mm favors the model.',
    'Measured-q persistence uses current dual-wrist forward kinematics in the base frame throughout each target chunk. There is no 210 mm fingertip offset on action targets. Jaw-state persistence is only illustrative on observed jaw angles <0.25 rad (open) or >1.0 rad (closed). Intermediate angles are excluded. Compare model_on_measured_jaw_rows_error on the identical support. Prior grip and speed baselines hold the last demonstration command preceding the window, excluding reset.',
    'Position error is Euclidean mm. Rotation error is geodesic degrees. Base errors use velocity in m/s and yaw in rad/s. body_error reproduces the legacy mixed-unit norm for comparison only.'
]


def inspect(path,data,layout,dest=None):
    code=load(path,data)
    report,detail=evaluate(data,code)
    src=path.parent
    label=src.parent.name+'/'+src.name
    if dest is None:dest=(OUT if layout=='original' else OUT/layout)/src.parent.name/src.name
    ref=src/'summary.json'
    if ref.exists():
        raw=json.loads(ref.read_text())
        label=raw.get('name',label)
        pooled=report['4']['window_weighted']
        for key in ('left_mm','right_mm','body_error'):
            official='base_error' if key=='body_error' else key
            if official in raw:
                require(abs(pooled[key]-raw[official])<max(.001,abs(raw[official])*1e-5),'Parent score mismatch '+key)
    summary=dict(layout=layout,source=str(path),sha256=sha256(path.read_bytes()).hexdigest(),name=label,
                 episodes=len(np.unique(data['episode'])),windows=len(code),methods=METHODS,horizons=report)
    save(dest/'summary.json',summary)
    atomic(dest/'episodes.csv',csv_report(detail))
    atomic(dest/'report.md',markdown(report,label))
    print(dest/'report.md',flush=True)
    return summary


def preflight(data,layout):
    pristine={k:data[k] for k in ('episode','ix','target')}
    pristine['code']=pristine['target'].copy()
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        p=Path(temp)/'predictions.npz'
        np.savez(p,**pristine)
        verified=load(p,data)
        perfect,_=evaluate(data,verified)
        for horizon in ('4','16'):
            for name in PHASES:
                group=perfect[horizon]['segments'][name]
                x=group['pooled']
                require((group['episodes']==49 or layout=='edges') and x.get('left_mm',0)==x.get('right_mm',0)==x.get('body_error',0)==0,
                        'Perfect prediction alignment')
                if not x['rows']:continue
                require(x['right_edge_hits']==x['right_edges'] and x['left_edge_hits']==x['left_edges'],
                        'Perfect edge recall')
                require(x['left_measured_q_mm']>0 and x['right_measured_q_mm']>0 and x['right_model_vs_measured_q_mm']<0,
                        'Measured pose persistence')
                require(x['right_deg']<.001 and x['left_deg']<.001,'Perfect orientation')
        # Perturb only stored imitation predictions, never a live action.
        bad=verified.copy()
        bad[...,3]+=.03
        bad[...,21:23]*=-1
        bad[...,18:21]=0.
        bad[...,23]+=.1
        bad[...,6:9]*=-1.
        np.savez(p,**dict(pristine,code=bad))
        changed,_=evaluate(data,load(p,data))
        for h in ('4','16'):
            for name in PHASES:
                m=changed[h]['segments'][name]['pooled']
                if not m['rows']:continue
                require(abs(m['right_mm']-30.)<.001 and m['left_mm']==0 and m['left_deg']>179.9,
                        'Perturbation not isolated')
                require(m['right_grip_error']==1 and m['left_grip_error']==1 and m['right_edge_hits']==0,
                        'Inverted jaw signs')
                require(abs(m['wheel_null_axis_mae']-.1)<1.e-5 and m['base_moving_pred_null'] in (1.,None),
                        'Null motion and residual')
        for key in ('episode','ix','target','code'):
            corrupt=pristine[key].copy()
            corrupt.flat[0]=-1 if key in ('episode','ix') else (np.nan if key=='code' else 1.e4)
            try:
                validate(dict(pristine,**{key:corrupt}),data)
            except ValueError:
                continue
            raise AssertionError('Corruption accepted '+key)
        if layout=='original':
            from generalist_demo_compare import compare
            root=Path(temp)/'synthetic'
            inspect(p,data,layout,dest=root/'1')
            np.savez(p,**pristine)
            inspect(p,data,layout,dest=root/'0')
            compare(root)
            pair=json.loads((root/'comparison.json').read_text())['paired'][0]
            require(abs(pair['changes']['wipe']['right_moving_mm']['mean_delta']+30)<.001,'Paired report discrepancy')
        edge_counts={k:{axis:sum(group['pooled'].get(axis+'_edges',0) for phase,group
                    in record['segments'].items() if phase in PHASES) for axis in ('left','right')}
                    for k,record in perfect.items()}
        print('Edge support',edge_counts)
        save((OUT if layout=='original' else OUT/layout)/'preflight.json',dict(status='pass',
             synthetic=True,layout=layout,episodes=49,windows=len(data['ix']),edge_counts=edge_counts,
            perfect=perfect['4']['window_weighted'],perturbed=changed['4']['window_weighted'],
            checks=['all six segments per episode','two horizons','edge direction','position','rotation',
                    'base null','wheel residual','split','indices','source targets','finiteness']))
    print('Synthetic preflight passed on 49 development episodes and',len(data['ix']),'windows',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--layout',choices=('original','extended','edges'),default='original')
    parser.add_argument('sources',nargs='*',type=Path)
    args=parser.parse_args()
    if not args.check and not args.sources:
        parser.error('Pass --check or a file or directory containing predictions.npz')
    torch.set_num_threads(1)
    data,rows=build(args.layout)
    save(OUT/'labels.json',dict(methods=METHODS,segments=list(PHASES),episodes=rows))
    if args.check:preflight(data,args.layout)
    for path in args.sources:
        files=[path] if path.is_file() else sorted(path.rglob('predictions.npz'))
        require(bool(files),'No prediction files found')
        for item in files:inspect(item,data,args.layout)


if __name__=='__main__':
    main()

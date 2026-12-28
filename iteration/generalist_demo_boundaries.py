"""Offline consistency across adjacent GR00T predictions under recorded observations.

All pairs are strict episode/time matches. No model is called and these
statistics neither generate action sequences nor modify the recorded samples.
"""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from generalist_demo_segments import load,norm,mean,save,atomic,csv_report
from generalist_demo_labels import OUT,PHASES,build,require


def pairs(data,d):
    t,ep=data['ix'],data['episode']
    where={(int(e),int(i)):k for k,(e,i) in enumerate(zip(ep,t))}
    j=np.array([where.get((int(e),int(i+d)),-1) for e,i in zip(ep,t)])
    i=np.flatnonzero(j>=0)
    j=j[i]
    require((ep[i]==ep[j]).all() and (t[j]==t[i]+d).all(),'Invalid pair')
    require(np.array_equal(data['target'][i,d:],data['target'][j,:16-d]),'Overlap mismatch')
    return i,j


def direction(u,v):
    return (u*v).sum(-1)/np.maximum(1.e-12,norm(u)*norm(v))


def score(data,code,d,i,j,axis,label):
    xyz=slice(3*axis,3*axis+3)
    truth=data['target']
    ref=truth[i,d,xyz]-truth[i,0,xyz]
    current=code[i,d,xyz]-code[i,0,xyz]
    next_window=code[j,0,xyz]-code[i,0,xyz]
    ref_jump=truth[j,0,xyz]-truth[i,d-1,xyz]
    jump=code[j,0,xyz]-code[i,d-1,xyz]
    drift=code[j,0,xyz]-code[i,d,xyz]
    edge=(truth[j,0,21+axis]>0)!=(truth[i,d-1,21+axis]>0)
    pred=(code[j,0,21+axis]>0)!=(code[i,d-1,21+axis]>0)
    hit=edge&pred&((code[j,0,21+axis]>0)==(truth[j,0,21+axis]>0))
    move=norm(ref)>.005
    stable=norm(ref)<.001
    a=direction(ref,current)[move]
    b=direction(ref,next_window)[move]
    return dict(delta=d,side=('left','right')[axis],sample=label,
        episodes=len(np.unique(data['episode'][i])),windows=len(i),moving=int(move.sum()),
        still=int(stable.sum()),reference_mm=mean(1e3*norm(ref)[move]),
        same_query_mm=mean(1e3*norm(current)[move]),next_query_mm=mean(1e3*norm(next_window)[move]),
        same_query_cos=mean(a),next_query_cos=mean(b),same_reverse=mean(a<0),next_reverse=mean(b<0),
        same_error_mm=mean(1e3*norm(current-ref)[move]),
        next_error_mm=mean(1e3*norm(next_window-ref)[move]),
        reference_jump_mm=mean(1e3*norm(ref_jump)),forecast_jump_mm=mean(1e3*norm(jump)),
        stationary_jump_mm=mean(1e3*norm(jump)[stable]),reference_stationary_jump_mm=mean(1e3*norm(ref_jump)[stable]),
        forecast_jump_p90_mm=float(np.percentile(1e3*norm(jump),90)),
        reference_jump_p90_mm=float(np.percentile(1e3*norm(ref_jump),90)),
        same_time_disagreement_mm=mean(1e3*norm(drift)),
        grip_edges=int(edge.sum()),grip_pred_edges=int(pred.sum()),grip_edge_hits=int(hit.sum()))


def run(data,code):
    rows=[]
    for d in (4,1,2,8,12):
        i,j=pairs(data,d)
        if not len(i):continue
        for label,use in [('all',np.ones(len(i),bool)),('grid',data['ix'][i]%d==0)]+[
                (phase,data['phase'][i,0]==s) for s,phase in enumerate(PHASES)]:
            if not use.any():continue
            for axis in (0,1):
                rows.append(score(data,code,d,i[use],j[use],axis,label))
    return rows


def display(result):
    lines=['# Development observations across neighboring query times','',
        'Matching uses episode number and exact query time, including interleaved sample starts. Grid starts are divisible by the corresponding gap in ticks. The sample counts and task mix change with gap, so comparisons should use rows with a common gap.','',
        'Cosines compare the observed reference displacement from t to t+gap with predicted displacement from the first query alone or from the first outputs of two successive queries. They use starts with reference displacement above 5 mm. Jumps compare t+gap−1 to the next query at t+gap across all pairs. Disagreement compares two forecasts for the same instant t+gap. These are teacher-forced results under demonstration observations.','']
    for trial,r in result.items():
        lines+=['## '+r['name'],'',
            '| Wrist | Starts | Episodes | Pairs | Moving | Same cosine | Next cosine | Reference jump mm | Forecast jump mm | Same time disagreement mm |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for x in r['rows']:
            if x['delta']!=4:continue
            fmt=lambda k:'—' if x[k] is None else f'{x[k]:.2f}'
            cells=[x['side'],x['sample'],str(x['episodes']),str(x['windows']),str(x['moving'])]+[
                fmt(k) for k in ('same_query_cos','next_query_cos','reference_jump_mm','forecast_jump_mm','same_time_disagreement_mm')]
            lines.append('| '+' | '.join(cells)+' |')
        lines+=['']
    return '\n'.join(lines)


def verify(data):
    rows=run(data,data['target'])
    for x in rows:
        require(x['same_time_disagreement_mm']==0 and x['reference_jump_mm']==x['forecast_jump_mm'],'Exact agreement')
        require(x['grip_edge_hits']==x['grip_edges']==x['grip_pred_edges'],'Exact matched switch')
        if x['moving']:require(x['same_query_cos']>.9999 and x['next_query_cos']>.9999,'Direction')
    bad=data['target'].copy()
    bad[:,4,3]+=.030
    r=next(x for x in run(data,bad) if x['sample']=='all' and x['delta']==4 and x['side']=='right')
    require(abs(r['same_time_disagreement_mm']-30)<.001 and r['next_error_mm']==0,'Forecast offset')
    print('Verified exact pairs, overlap, switches and perturbation',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=int)
    p.add_argument('--layout',choices=('original','extended','edges'),default='original')
    p.add_argument('--check',action='store_true')
    p.add_argument('--input',type=Path,default=Path('out/recheck/night-generalist-dev'))
    a=p.parse_args()
    torch.set_num_threads(1)
    data,_=build(a.layout)
    if a.check:verify(data)
    path=a.input/str(a.job)
    root=(OUT if a.layout=='original' else OUT/a.layout)/str(a.job)
    result={}
    for f in sorted(path.glob('*/predictions.npz')):
        summ=f.parent/'summary.json'
        if not summ.is_file():continue
        code=load(f,data)
        name=json.loads(summ.read_text())['name']
        rows=run(data,code)
        key=f.parent.name
        result[key]=dict(name=name,source=str(f),rows=rows)
        atomic(root/key/'boundaries.csv',csv_report(rows))
        print(key,name,[(x['sample'],x['moving'],*[round(x[k],2) if x[k]!=None else None for k in
            ('same_query_cos','next_query_cos','forecast_jump_mm','reference_jump_mm','same_time_disagreement_mm')])
            for x in rows if x['side']=='right' and x['delta']==4 and x['sample'] in ('all','grid')],flush=True)
    require(result,'No complete predictions')
    save(root/'boundaries.json',result)
    atomic(root/'boundaries.md',display(result))


if __name__=='__main__':
    main()


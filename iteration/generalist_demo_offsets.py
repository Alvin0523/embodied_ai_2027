"""Development-only forecast timing, wrist alignment, motion and grip audit.

No inference, command generation or scheduling. Supply the numerical job ID
from night-generalist-dev. A complete prediction file and summary are needed.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from generalist_demo_labels import OUT,PHASES,build,dev_manifest,source,require
from generalist_demo_segments import load,features,metrics,save,atomic,csv_report,norm,mean

LAGS=np.arange(-8,9)
SIDES=('left','right')


def reference(data):
    """Dense command rows around the dev starts. Restrict to one common support."""
    ref=np.zeros((len(data['ix']),20,6),dtype=np.float32)
    valid=np.zeros(len(ref),bool)
    for row in dev_manifest():
        a,_=source(row)
        pos=np.flatnonzero(data['episode']==int(row['episode']))
        ix=data['ix'][pos]
        t=ix[:,None]+np.arange(-8,12)
        valid[pos]=(ix>=8)&(ix+11<len(a))
        ref[pos]=a[:,[0,1,2,7,8,9]][np.clip(t,0,len(a)-1)]
    require(np.array_equal(ref[:,8:12],data['target'][:,:4,:6]),'Source row mismatch')
    return ref,valid


def timing(data,code,ref,valid):
    checks=[]
    motions=[]
    for k,side in enumerate(SIDES):
        xyz=slice(3*k,3*k+3)
        truth=data['target'][:,:,xyz]
        pred=code[:,:,xyz]
        # Fixed support per side irrespective of lag or projection offset.
        moved=valid&(norm(ref[:,12,xyz]-ref[:,4,xyz])>.015)
        for segment in ('all',)+PHASES:
            use=moved.copy()
            if segment!='all':
                use&=data['phase'][:,0]==PHASES.index(segment)
            if not use.any():
                continue
            for h in range(4):
                actual=ref[use,h:h+len(LAGS),xyz]
                dist=1000*norm(pred[use,h,None,:]-actual).mean(0,dtype=np.float64)
                checks.append(dict(side=side,segment=segment,h=h,n=int(use.sum()),
                    best_lag=int(LAGS[dist.argmin()]),best_mm=float(dist.min()),
                    matched_mm=float(dist[8]),prior_command_mm=float(dist[7-h]),
                    lag_errors_mm=dist.tolist()))
        dp=pred[:,3]-pred[:,0]
        dt=truth[:,3]-truth[:,0]
        moving=norm(dt)>.005
        for segment in ('all',)+PHASES:
            use=moving.copy()
            if segment!='all':
                use&=data['phase'][:,0]==PHASES.index(segment)
            if not use.any():
                continue
            dp1,dt1=dp[use],dt[use]
            amp=norm(dp1)
            cos=(dp1*dt1).sum(-1)/np.maximum(1.e-10,amp*norm(dt1))
            motions.append(dict(segment=segment,side=side,n=int(use.sum()),
                target_mm=mean(1000*norm(dt1)),pred_mm=mean(1000*amp),
                error_mm=mean(1000*norm(dp1-dt1)),null=mean(amp<.001),
                cosine=mean(cos),backwards=mean(cos<0)))
    return dict(lags=LAGS.tolist(),alignment=checks,displacement=motions)


def detailed(data,code):
    m=features(data,code)
    rows=[]
    for h in range(16):
        idx=np.arange(h,len(code)*16,16)
        rows.append(dict(h=h,segment='all',**metrics(m,idx)))
        for k,segment in enumerate(PHASES):
            rows.append(dict(h=h,segment=segment,**metrics(m,idx[m['phase'][idx]==k])))
    return rows


def report(z):
    lines=['# Command alignment by action index','',z['name'],'',
        'Offset 0 forecasts the command at the indexed observation. Offset 3 is the fourth command in the evaluated prefix. Each row uses every sampled window once. Velocity is in mm/s and wrist orientation is in degrees.','',
        '| Offset | Left mm | Right mm | Right previous mm | Right measured FK mm | Right rotation | Right grip error % | Exact right edges | Planar velocity error |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in z['offsets']:
        if r['segment']=='all':
            lines.append(f"| {r['h']} | {r['left_mm']:.1f} | {r['right_mm']:.1f} | {r['right_hold_baseline_mm']:.1f} | {r['right_measured_q_mm']:.1f} | {r['right_deg']:.2f} | {100*r['right_grip_error']:.2f} | {r['right_edge_hits']}/{r['right_edges']} | {1000*r['base_xy_error']:.1f} |")
    lines+=['','## Temporal alignment on moving windows','',
        'Compare a forecast at t+h with recorded commands at t+h+lag. A negative lag means the prediction is nearer earlier commands. Each side uses starts where the reference moves over 15 mm between t−4 and t+4 and the full lag range is available. Every offset and lag for that side uses identical starts. These are associations and cannot prove clock errors.','',
        '| Side | Offset | Windows | Nominal mm | To t−1 mm | Best lag in ticks | Best mm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in z['alignment']:
        if r['segment']=='all':
            lines.append(f"| {r['side']} | {r['h']} | {r['n']} | {r['matched_mm']:.2f} | {r['prior_command_mm']:.2f} | {r['best_lag']} | {r['best_mm']:.2f} |")
    lines+=['','## Displacement from the first to the fourth forecast','',
            'The reference moves over 5 mm between t and t+3. Reverse means a negative dot product with the reference displacement. A stationary forecast has cosine zero.','',
            '| Side | Segment | Windows | Reference mm | Forecast mm | Error mm | Mean cosine | Reverse % | Under 1 mm % |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in z['displacement']:
        lines.append(f"| {r['side']} | {r['segment']} | {r['n']} | {r['target_mm']:.1f} | {r['pred_mm']:.1f} | {r['error_mm']:.1f} | {r['cosine']:.3f} | {100*r['backwards']:.1f} | {100*r['null']:.1f} |")
    return '\n'.join(lines)+'\n'


def check(data,ref,valid):
    target=data['target']
    perfect=timing(data,target,ref,valid)
    require(all(x['matched_mm']==0 and x['best_lag']==0 for x in perfect['alignment']),'Zero lag')
    delayed=target.copy()
    delayed[:,:4,:6]=ref[:,6:10]
    shifted=timing(data,delayed,ref,valid)
    require(all(x['best_lag']==-2 and x['best_mm']==0 for x in shifted['alignment']),'Two tick lag')
    require(all(x['error_mm']==0 for x in perfect['displacement']),'Zero displacement error')
    changed=target.copy()
    changed[:,3,3]+=.03
    changed[:,3,22]*=-1
    for x in detailed(data,changed):
        if not x['rows']:continue
        require(abs(x['right_mm']-(30 if x['h']==3 else 0))<.001,'Wrong offset position')
        require(x['right_grip_error']==int(x['h']==3),'Wrong offset sign')
    print('Pass: dense temporal offset, displacement, fourth-command-only perturbation',flush=True)


def audit(path,data,ref,valid,dest):
    code=load(path/'predictions.npz',data)
    r=json.loads((path/'summary.json').read_text())
    z=dict(name=r['name'],source=str(path),windows=len(code),offsets=detailed(data,code),
           **timing(data,code,ref,valid))
    rows=[x for x in z['offsets'] if x['segment']=='all'][:4]
    require(abs(np.mean([x['right_mm'] for x in rows])-r['right_mm'])<.002,'Aggregate discrepancy')
    save(dest/'offsets.json',z)
    atomic(dest/'offsets.csv',csv_report(z['offsets']))
    atomic(dest/'offsets.md',report(z))
    print(path.name,r['name'],'right',[(round(x['right_mm'],1),x['best_lag']) for x in
          [dict(a,**b) for a,b in zip(rows,[x for x in z['alignment'] if x['side']=='right' and x['segment']=='all'])]],
          'motion',[round(x['cosine'],2) for x in z['displacement'] if x['segment']=='all'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=int)
    p.add_argument('--wait',type=int,default=0,help='maximum seconds to watch for the requested reports')
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--check',action='store_true')
    p.add_argument('--layout',choices=('original','extended','edges'),default='original')
    args=p.parse_args()
    torch.set_num_threads(1)
    data,_=build(args.layout)
    ref,valid=reference(data)
    if args.check:check(data,ref,valid)
    root=Path('out/recheck/night-generalist-dev')/str(args.job)
    dest=(OUT if args.layout=='original' else OUT/args.layout)/str(args.job)
    end=time.monotonic()+args.wait
    done=set()
    while True:
        for path in sorted(root.glob('[0-9]*')):
            if path in done or not all((path/x).is_file() for x in ('summary.json','predictions.npz')):
                continue
            audit(path,data,ref,valid,dest/path.name)
            done.add(path)
        if len(done)>=args.count or time.monotonic()>=end:break
        time.sleep(10)
    print('Completed',len(done),'prediction sets',flush=True)


if __name__=='__main__':
    main()


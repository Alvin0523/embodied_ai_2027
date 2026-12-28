"""Compare development segment reports from the same cache without a composite score."""
import argparse
from pathlib import Path
import csv
import json
import numpy as np

from generalist_demo_segments import OUT,PHASES,save,atomic,require


def table(rows):
    def num(x):
        return f'{x:.1f}' if x is not None else '—'
    lines=['# GR00T development imitation across task segments','',
           'Each cell below averages the indicated wrist position error across development episodes. '
           'Lengths are in millimetres. Only target rows with more than 5 mm motion from the preceding '
           'demonstration command contribute. The first four outputs use the shortest available lead. '
           'The hold row describes the error from repeating that command.','']
    for side in ('left','right'):
        lines+=['## '+side.capitalize()+' wrist during movement','',
            '| Variant | '+' | '.join(PHASES)+' |','|---|'+'---:|'*len(PHASES)]
        first=rows[0]
        for label,values in [('Prior command',first[side+'_hold']),('Measured FK',first[side+'_measured'])]+[(r['name'],r[side+'_moving_mm']) for r in rows]:
            lines.append('| '+label+' | '+' | '.join(num(values[k]) for k in PHASES)+' |')
        lines.append('')
    lines+=['## Right gripper transitions','',
            'Hits use an exact sign change in the demonstrated direction on the target frame. The first four '
            'outputs cover fewer events than the 16-step forecast. Longer-horizon hits may fall outside executed commands.','',
            '| Variant | Horizon | '+' | '.join(PHASES)+' |','|---|---:|'+'---:|'*len(PHASES)]
    for r in rows:
        for h in ('4-grid','4','16'):
            lines.append('| '+r['name']+' | '+h+' | '+' | '.join(
                str(r['right_edges'][h][k][0])+'/'+str(r['right_edges'][h][k][1]) for k in PHASES)+' |')
    lines+=['','## Mobile base','',
            'Planar velocity error in mm/s on rows where the demonstration exceeds 20 mm/s. '
            'The prior command row holds the previous speed on non-reset windows. The stationary row measures the demonstrated velocity magnitude.','',
            '| Variant | '+' | '.join(PHASES)+' |','|---|'+'---:|'*len(PHASES)]
    for label,values in [('Stationary',first['base_zero']),('Prior command',first['base_prior'])]+[(r['name'],r['base_error']) for r in rows]:
        lines.append('| '+label+' | '+' | '.join(num(values[k]) for k in PHASES)+' |')
    lines+=['','Each segment has its own support. The weak labels permit overlaps in task intent. '
            'Review the per-model reports for orientation, false closures, stationary-arm drift, episode counts, '
            'and uncertainty. These offline comparisons do not establish simulator scores.','']
    return '\n'.join(lines)


def reduce(path):
    doc=json.loads(path.read_text())
    h=doc['horizons']
    def metric(key,factor=1):
        result={}
        for s in PHASES:
            v=h['4']['segments'][s]['macro'].get(key)
            result[s]=None if v is None else v*factor
        return result
    edges={}
    for key in ('4','4-grid','16'):
        edges[key]={}
        for s in PHASES:
            pooled=h[key]['segments'][s]['pooled']
            edges[key][s]=[pooled.get('right_edge_hits',0),pooled.get('right_edges',0)]
    return dict(name=doc['name'],trial=path.parent.name,windows=doc['windows'],layout=doc['layout'],
        left_hold=metric('left_moving_hold_mm'),right_hold=metric('right_moving_hold_mm'),
        left_measured=metric('left_moving_measured_q_mm'),right_measured=metric('right_moving_measured_q_mm'),
        base_prior=metric('base_active_hold_error',1000),
        left_moving_mm=metric('left_moving_mm'),right_moving_mm=metric('right_moving_mm'),
        base_zero=metric('base_active_null_error',1000),base_error=metric('base_active_xy_error',1000),
        right_edges=edges)


def compare(base):
    paths=sorted(base.glob('*/summary.json'))
    require(bool(paths),'No segment reports')
    rows=[reduce(p) for p in paths]
    for row in rows[1:]:
        for key in ('layout','windows','left_hold','right_hold','base_zero'):
            require(rows[0][key]==row[key],'Different development coverage '+key)
    pairs=[]
    models={}
    for path in paths:
        with (path.parent/'episodes.csv').open() as stream:
            models[path.parent.name]={(int(r['episode']),r['segment']):r for r in csv.DictReader(stream)
                                      if r['horizon']=='4' and r['segment'] in PHASES}
    rng=np.random.default_rng(349)
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            x,y=models[a['trial']],models[b['trial']]
            require(set(x)==set(y),'Unpaired development coverage')
            changes={}
            for s in PHASES:
                changes[s]={}
                for key in ('left_moving_mm','right_moving_mm','base_active_xy_error'):
                    d=np.array([float(x[k][key])-float(y[k][key]) for k in x
                                if k[1]==s and x[k][key] and y[k][key]])
                    if not len(d):continue
                    means=rng.choice(d,(1000,len(d))).mean(axis=1)
                    changes[s][key]=dict(episodes=len(d),mean_delta=float(d.mean()),
                         interval95=np.percentile(means,[2.5,97.5]).tolist(),lower=int((d<0).sum()))
            pairs.append(dict(a=a['name'],b=b['name'],changes=changes))
    save(base/'comparison.json',dict(rows=rows,paired=pairs,
         description='A minus B, with paired development episodes resampled independently per metric. Descriptive 95% bootstrap intervals do not correct for multiple comparisons. Base pair differences in m/s.'))
    atomic(base/'comparison.md',table(rows))
    print(base/'comparison.md',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',type=int)
    p.add_argument('--layout',choices=['original','extended','edges'],default='original')
    args=p.parse_args()
    parent=OUT if args.layout=='original' else OUT/args.layout
    compare(parent/str(args.job))

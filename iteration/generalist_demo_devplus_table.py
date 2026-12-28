"""Human-readable matched comparisons from completed devplus CPU audits."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from generalist_demo_devplus import ROOT,TOTAL,read,require
from generalist_demo_segments import save,atomic
from generalist_demo_labels import PHASES


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def extract(folder):
    doc=read(folder/'summary.json')
    require(doc['windows']==TOTAL and doc['layout']=='devplus','Incorrect evaluation layout')
    cohorts={x['cohort']:x for x in table(folder/'cohorts.csv') if x['episode']=='all'}
    grip={(x['side'],x['direction'],x['view']):x for x in table(folder/'grip-groups.csv') if x['offset']=='-1'}
    matched=[x for x in table(folder/'grip-events.csv') if x['view']=='grid']
    require(len(matched)==690,'Incomplete gripper audit')
    b=[x for x in table(folder/'boundaries.csv') if x['delta']=='4' and x['sample']=='grid']
    d={x['side']:x for x in b}
    right=cohorts['four_tick_grid']
    # Count all predicted sign transitions, including mistaken changes on
    # frames with no demonstrated switch and changes in the wrong direction.
    row=dict(name=doc['name'],trial=folder.name,edges={},per_segment={},cohorts={},bounds={})
    for side in ('left','right'):
        for direction in ('close','open'):
            item=grip[side,direction,'grid']
            support=int(item['events'])
            require(support==(343 if side=='right' else 2),'Wrong event support')
            events=dict(n=support,exact=int(item['exact']),state=int(item['state_hit']),
                        prefix=int(item['prefix_sign_correct']),
                        midpoint=int(grip[side,direction,'midpoint']['exact']),
                        onset=int(grip[side,direction,'onset']['state_hit']))
            chosen=[x for x in matched if x['side']==side and x['direction']==direction]
            for k in range(4):
                sub=[x for x in chosen if x['offset']==str(k)]
                events['h'+str(k)]=[sum(x['exact']=='True' for x in sub),len(sub)]
            row['edges'][side+'_'+direction]=events
        hits=sum(row['edges'][side+'_'+k]['exact'] for k in ('open','close'))
        require(hits==int(right[side+'_edge_hits']),'Event hits disagree')
        row[side+'_extra_changes']=int(right[side+'_pred_edges'])-hits
        row['bounds'][side]={k:float(d[side][k]) for k in ('windows','moving','same_query_cos',
            'next_query_cos','reference_jump_mm','forecast_jump_mm','same_time_disagreement_mm')}
    for name in ('original','all','four_tick_grid','zero_approach_postreset','nonzero_drive'):
        r=cohorts[name]
        row['cohorts'][name]={k:float(r[k]) if r[k] else None for k in
            ('rows','left_mm','right_mm','left_deg','right_deg','left_quiet_mm','right_quiet_mm',
             'left_moving_mm','right_moving_mm','base_active_xy_error','base_yaw_error','base_idle_pred_motion')}
    for phase in PHASES:
        g=doc['horizons']['4-grid']['segments'][phase]
        p=g['pooled']
        m=g['macro']
        events=[x for x in matched if x['side']=='right' and x['phase']==phase]
        item=dict(rows=p['rows'],interior=g['interior']['rows'],episodes=g['episodes'],
                  left=m.get('left_moving_mm'),right=m.get('right_moving_mm'),
                  base=m.get('base_active_xy_error'))
        for direction in ('open','close'):
            sub=[x for x in events if x['direction']==direction]
            item[direction]=[sum(x['exact']=='True' for x in sub),len(sub)]
        row['per_segment'][phase]=item
    return row


def markdown(records):
    def n(x,d=1):return '—' if x is None else f'{x:.{d}f}'
    def frac(pair):return f'{pair[0]}/{pair[1]}' if pair[1] else '—'
    lines=['# Matched development diagnostics','',
        'Each frozen model sees the same 11,495 unique observations from 49 expert demonstrations. Each window forecasts 16 commands. The next four are used for short-horizon error. The original 9,798-window sample is retained separately to avoid confusing a change in event coverage with a change in performance. These comparisons cannot establish simulator success.','',
        '## Original observations','',
        '| Model | Left mm | Right mm | Left degrees | Right degrees | Moving base mm/s | Idle base moves % |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in records:
        x=row['cohorts']['original']
        lines.append('| '+' | '.join([row['name']]+[n(x[k]) for k in ('left_mm','right_mm','left_deg','right_deg')]+
            [n(1000*x['base_active_xy_error']),n(100*x['base_idle_pred_motion'])])+' |')
    lines+=['','## Initiating right-gripper commands','',
        'Each direction has 343 events. Grid matches require a correct sign change on the exact reference frame at the reset-aligned four-tick cadence. At offset zero the previous command is the observed demonstration command. Midpoint uses a query two ticks before the event. Onset uses one exactly at the event and scores the predicted sign. Extra changes count all predicted grid sign changes without an exact directional match.','',
        '| Model | Grid close | Grid release | Extra changes | Midpoint close | Midpoint release | Onset close | Onset release |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        c,r=row['edges']['right_close'],row['edges']['right_open']
        lines.append('| '+' | '.join([row['name']]+[str(v) for v in
            (c['exact'],r['exact'],row['right_extra_changes'],c['midpoint'],r['midpoint'],c['onset'],r['onset'])])+' |')
    lines+=['','## Four-tick boundary motion','',
        'The same-query cosine compares displacement forecast from the initial observation with reference displacement over four ticks. The next-query cosine uses two successive observations. The boundary jump compares the fourth forecast to the first forecast after refreshing observations. It uses every matched pair, while cosine uses only displacements over 5 mm.','',
        '| Model | Wrist | Pairs | Moving | Same query | Next query | Jump mm | Demo jump mm |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in records:
        for side,x in row['bounds'].items():
            lines.append('| '+' | '.join([row['name'],side,str(int(x['windows'])),str(int(x['moving'])),
                n(x['same_query_cos'],2),n(x['next_query_cos'],2),n(x['forecast_jump_mm']),n(x['reference_jump_mm'])])+' |')
    lines+=['','## Approximate segments on the four-tick grid','',
        'Segment names are weak retrospective labels. Interior rows exclude ambiguous periods. Wrist and base error average episodes with measurable motion. Switch counts pool distinct events.','',
        '| Model | Segment | Rows | Interior | Left mm | Right mm | Base mm/s | Close | Release |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        for name,x in row['per_segment'].items():
            base=None if x['base'] is None else 1000*x['base']
            lines.append('| '+' | '.join([row['name'],name,str(x['rows']),str(x['interior']),n(x['left']),
                n(x['right']),n(base),frac(x['close']),frac(x['open'])])+' |')
    return '\n'.join(lines)+'\n'


def create(dest):
    records=[extract(f.parent) for f in sorted(dest.glob('*/summary.json'))]
    require(records,'No reports')
    save(dest/'matched.json',records)
    atomic(dest/'matched.md',markdown(records))
    print(dest/'matched.md')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',type=int)
    create(ROOT/str(p.parse_args().job))


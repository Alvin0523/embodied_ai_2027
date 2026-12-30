"""Audit first-reset GR00T comparisons against the frozen 20-start development order."""
from pathlib import Path
import argparse
from collections import Counter
import json
import numpy as np

ROOT=Path('out/recheck')
G=ROOT/'g1'
LABELS=['nominal']*2+['x']*2+['y']*2+['yaw']*2+['corner']*8+['extra']*4

def read(p):
    return json.loads(p.read_text())

def collect(root):
    scenes=read(G/'scenes/development.json')['scenes']
    job=(root/'job.id').read_text().strip()
    plan=read(root/'plan.json')
    groups=[r['cases'] for r in plan] if isinstance(plan,list) else plan['groups']
    table=[]
    for i,cases in enumerate(groups):
        for side,spec in enumerate(cases):
            scene=spec['scene']
            k=scenes.index(scene)
            assert spec['rate']==50 and spec['rng']==611+k
            p=root/job/str(i)/str(side)
            row=dict(i=k,scene=scene,group=LABELS[k],source=str(p),status='unfinished')
            table.append(row)
            if not (p/'summary.json').is_file():
                continue
            data=read(p/'summary.json')
            assert data['scene']==scene and data['controller']=='model-only' and not data['assisted']
            assert data['max_command_difference']<1e-5 and data['prompts']==1
            assert data['steps']==spec['steps'] or data['complete']
            assert data['variant']==spec['variant']
            assert data['prefix']==spec['prefix'] and data['rate']==spec['rate']
            assert data['score']==len(data['events'])==sum(data['points'].values())
            assert not (set(data['events']) ^ {k for k,v in data['points'].items() if v})
            with np.load(p/'trace.npz') as trace:
                cmd=trace['cmd']
                mapping=trace['mapping']
                assert cmd.shape==(data['steps'],20)
                assert np.allclose(trace['chunks'][mapping[:,0],mapping[:,1]],cmd,rtol=0,atol=1e-6)
            row.update(status='complete' if data['complete'] else 'preview',score=data['score'],
                variant=spec['variant'],replan=spec['prefix'],ticks=data['steps'],events=data['events'],
                errors=data['max_command_difference'],left_closed=bool((cmd[:,14]<0).any()),
                right_closed=bool((cmd[:,15]<0).any()),premature=data['premature'])
    assert len(table)==len({r['scene'] for r in table})
    return table

def describe(table):
    out={}
    for key in ['all','nominal','x','y','yaw','corner','extra']:
        target=[r for r in table if key=='all' or r['group']==key]
        rows=[r for r in target if 'score' in r]
        if not rows:continue
        event_counts=Counter(e for r in rows for e in r['events'])
        out[key]=dict(finished=len(rows),planned=len(target),complete=sum(r['status']=='complete' for r in rows),
            mean_points=sum(r['score'] for r in rows)/len(rows),scores=dict(Counter(r['score'] for r in rows)),
            events=dict(event_counts),any_close=sum(r['left_closed'] or r['right_closed'] for r in rows),
            early_right=sum(r['premature'] for r in rows))
    return out

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('names',nargs='+')
    cli.add_argument('--save',action='store_true')
    opts=cli.parse_args()
    for name in opts.names:
        root=ROOT/name if name.startswith('night-') else G/'eval'/name
        rows=collect(root)
        desc=describe(rows)
        print(name,desc.get('all','waiting'))
        if opts.save:
            dest=root/'verified-development.json'
            temp=dest.with_suffix('.new')
            temp.write_text(json.dumps(dict(summary=desc,rows=rows),indent=2))
            temp.replace(dest)

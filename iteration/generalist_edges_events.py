"""Evaluation-only event references for a four-command deployment cadence.

Each genuine dev change appears once, anchored to a chunk starting on the
deployment grid. Load only policy observations from a selected row. Use
arm, tick and offset to score the result after prediction.
"""
import json
import numpy as np
from generalist_edges import DEV_FEATURES,DEV_ALIGNED,EVAL,D,J,cached,atomic,records

def references():
    dev=records('dev')
    for i,rec in dev.items():
        assert rec['split']=='dev'
        old=cached(D/f'{i:03}.pt')
        assert old['dev'].all() and (old['episode']==i).all()
        original={int(t):k for k,t in enumerate(old['ix'].tolist())}
        added={t:k for k,t in enumerate(rec['indices'])}
        assert not original.keys()&added.keys()
        def locate(t):
            if t in original:return dict(source='original',row=original[t],start=t)
            assert t in added
            return dict(source='evaluation-only',row=added[t],start=t)
        for arm in ('left','right'):
            for t in rec[arm]:
                grid=t-t%4
                yield dict(episode=i,arm=arm,tick=t,offset=t%4,grid=locate(grid),
                           midpoint=locate(t-2),onset=locate(t))

def caches(ref,view='grid'):
    """Two paths for an event reference. The aligned side is always dev-only."""
    item=ref[view]
    original=item['source']=='original'
    assert original or item['source']=='evaluation-only'
    name=f"{ref['episode']:03}.pt"
    return (J if original else DEV_FEATURES)/name,(D if original else DEV_ALIGNED)/name

if __name__=='__main__':
    data=list(references())
    assert len(data)==len(set((r['episode'],r['arm'],r['tick']) for r in data))
    assert len(set(r['episode'] for r in data))==49
    assert all(r['grid']['start']%4==0 and r['grid']['start']+r['offset']==r['tick'] for r in data)
    summary=dict(events=len(data),episodes=49,offset_counts=np.bincount([r['offset'] for r in data]).tolist(),
                 grid_rows_from_edge_cache=sum(r['grid']['source']=='evaluation-only' for r in data))
    atomic(EVAL/'event-refs.json',dict(summary=summary,events=data))
    print('DEV INDEX',summary)

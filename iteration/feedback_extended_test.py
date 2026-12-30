"""Review the late visual hold on archived public snapshots, including forced vetoes."""
from pathlib import Path
import json,sys
from feedback_seat_live import MultiSeat,np,close_view,twelve_views
from feedback_renewal_test import Recorded

def trial(meta,enable,force=False,change=0.):
    rows=meta['rows']
    g=MultiSeat.__new__(MultiSeat)
    g.old=Recorded([r['event']for r in rows if r['event']])
    g.audit=[]
    g.watch=g.renewal=g.corroborate=True
    g.check_late=enable
    g.recheck=None
    g.extended=False
    prev=0
    ready=0
    renewed=permit=None
    activated=False
    for row in rows:
        t=row['t']
        if force and t<=476:continue
        if force and not activated:
            g.recheck=np.array([2.,2.,2.])
            activated=True
        if t>956:break
        if t!=prev+4:ready=0
        prev=t
        recorded=row.get('recorded') if t<=476 else None
        scores=recorded or row.get('estimated')
        g.belief=[float(x+change)for x in scores]if scores and (t<=476 or g.recheck is not None or g.extended)else None
        g.fresh=g.belief is not None
        g.shift=(row.get('recorded_shift')if recorded else None) or row.get('shift')
        g.stable_frame=bool(row['opened']>=12 and 0.<row['delta']<6.)
        g.old.lost=not row['valid']
        g.old.ordinary=row['ordinary']
        eligible=g.update(None,None,row['angle'],t)
        if g.audit[-1].get('renewed'):renewed=t
        ready=ready+1 if eligible and row['opened']>=12 and row['delta']<6. else 0
        if ready>=4:
            permit=t
            break
    return renewed,permit

def test(root):
    inputs=[]
    for path in sorted(root.glob('*.json')):
        if path.stem=='summary':continue
        meta=json.loads(path.read_text())
        if not isinstance(meta,dict)or 'rows' not in meta:continue
        inputs.append(meta)
    print('records',len(inputs))
    assert len(inputs)>=34
    bad=[]
    for meta in inputs:
        prior=trial(meta,False)
        prop=trial(meta,True)
        forced=trial(meta,True,True)
        if forced[1] is not None and meta['credit'] is None:bad.append(meta['path'])
        if prior!=prop or meta['scene'] in (8365,1495):
            print(meta['path'],prior,prop,forced)
        if meta['path']=='look-both/101629/2':
            assert prior==(None,None)and prop==(524,540)
            for change in (-.01,.01):
                assert trial(meta,True,change=change)[1]is not None
        elif meta['path']=='whole-client/101426/19':
            assert prior==prop==(380,396)
        else:assert prior==prop
    assert not bad,bad
    print('No additional false approvals in forced late-window tests.')
    p=dict(classic=True,fresh=True,scores=[.97,.34,.98],elapsed=500,displacement=[0.,0.,.09])
    v=dict(edge=True,centered=True,elapsed=500,rise=.07,disagreement=1.)
    assert close_view(v,p,0.,True)
    for x in [dict(edge=False),dict(centered=False),dict(fallback=True),dict(disagreement=4.),dict(elapsed=0),dict(rise=float('inf'))]:
        assert not close_view(dict(v,**x),p,0.,True)
    for x in [dict(scores=[.96,.29,.99]),dict(fresh=False),dict(classic=False),dict(displacement=[0.,0.,.06]),dict(scores=[1.,np.nan,1.])]:
        assert not close_view(v,dict(p,**x),0.,True)
    assert not close_view(v,p,.46,True) and not close_view(v,p,.03,False)
    h=[dict(elapsed=t,close_view=True)for t in range(480,528,4)]
    assert twelve_views(h) and not twelve_views(h[:-1])
    h[3]['elapsed']+=4
    assert not twelve_views(h)
if __name__=='__main__':test(Path(sys.argv[1]))

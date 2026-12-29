"""Check that the expert cap only decelerates a valid lower command."""
from pathlib import Path
from collections import Counter
import sys,json
import numpy as np
from feedback_descent_fit import windows,logistic,predict
from hybrid_install import ExpertDescent,descent_features,descent_risk
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def check_plan():
    base={r['scene']:r for r in plan_for('whole-touch')}
    rows=plan_for('whole-descent')
    assert len(rows)==len(base)==len({r['scene']for r in rows})==20
    for j in range(10):assert cases(rows,j)==(2*j,2*j+1)
    for r in rows:assert r==dict(base[r['scene']],expert_descent=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,
              release_guard='unwind',insertion='reactive',expert_descent=True)
    Profile(**opts)
    for q in ({'landing':True},{'soft_mount':True},{'expert_descent':1},
              {'release_guard':'clear'},{'insertion':'mount'}):
        try:Profile(**{**opts,**q})
        except ValueError:continue
        raise AssertionError(q)


def replay(path):
    group=Counter()
    step=.015469932928681374
    windows_checked=0
    samples={}
    entries=list(windows(json.loads(path.read_text()),descent_features))
    earlier=np.array([int(k.split('/')[-2])<=102778 for k,x,v,i in entries])
    inputs=np.stack([x for k,x,v,i in entries])
    targets=np.array([not v['seated']for k,x,v,i in entries])
    # The live model is fit to all 108 earlier examples. The leave-one-start-out
    # screen in the fit report uses a different model for each early fold.
    computed=predict(logistic(inputs[earlier],targets[earlier]),inputs)
    for (key,x,v,index),expected in zip(entries,computed):
        rows=v['rows']
        q=[dict(j,wrist_lead_xy=j['wrist'][:2]) for j in rows]
        approach=ExpertDescent()
        p=descent_risk(x)
        assert abs(p-expected)<.00001
        windows_checked+=1
        changes=0
        for i in range(min(len(q),index+16)):
            row=q[i];h=-row['goal'][2];residual=row['actual_goal'][:2]
            amount=float(np.clip(.22*(.016285419464111328-h),-step,step))
            value=approach.step(q[:i+1],h,residual,amount,step)
            assert np.isfinite(value)
            if i==index:assert abs(row['descent_risk']-p)<1.e-9
            if value!=amount:
                assert amount<value<0. and p>=.50 and .05<=h<.123
                assert index<=i<index+12
                assert -value<=step
                changes+=1
        group[p>=.5,bool(changes),v['seated']]+=1
        assert bool(changes)==(p>=.5)
        if changes:samples[key]=(q[:index+1],-q[index]['goal'][2],q[index]['actual_goal'][:2])
    assert windows_checked==216 and len(samples)==int(sum(computed>=.50))
    assert sum((computed>=.50)&~earlier)==21 and sum((computed>=.50)&~earlier&targets)==15
    print('Replayed downstroke screen',group)
    assert any('whole-cleaning' in k for k in samples)
    hist,h,residual=next(iter(samples.values()))
    def check(override):
        return hist[:-1]+[dict(hist[-1],**override)]
    for change in (dict(wrist_lead_xy=None),dict(grip=1.),dict(xy=.08),dict(error=.12),
                   dict(lag=.081),dict(lag=np.nan),dict(phase='carry'),dict(tick=200000)):
        assert descent_features(check(change),h,residual) is None
    assert descent_features(hist,h,[np.nan,.0]) is None
    assert descent_features(hist,h,[.08,.0]) is None
    assert descent_features(hist[-3:],h,residual) is None
    for height in (.095,.125):
        assert descent_features(hist,height,residual) is None
    for change in (dict(grip=1.),dict(xy=.05),dict(error=.102),dict(phase='carry'),
                   dict(lag=.08),dict(tick=hist[-1]['tick']+8)):
        w=ExpertDescent()
        assert -step<w.step(hist,h,residual,-step,step)<0.
        new=dict(hist[-1],tick=hist[-1]['tick']+4)
        new.update(change)
        assert w.step(hist+[new],h,residual,-step,step)==-step
        assert w.begin is None
    for a in (.008,0.,-.003,-.0001):
        assert ExpertDescent().step(hist,h,residual,a,step)==a
    w=ExpertDescent()
    t=hist[-1]['tick']
    for i in range(13):
        if i:hist=hist+[dict(hist[-1],tick=t+4*i)]
        hnow=h if not i else .073
        changed=w.step(hist,hnow,residual,-step,step)!=-step
        assert changed==(i<12)
    print('No change for bad tracking, shifted reference, lost grip or lift')


if __name__=='__main__':
    check_plan()
    replay(Path(sys.argv[1]))
    print('Profile guards and intervention limits passed')

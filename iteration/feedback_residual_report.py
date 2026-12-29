"""Post-run comparisons. Never import this module from the participant client."""
from collections import Counter
from pathlib import Path
import json,math,statistics
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_contact_learn import R,CODE,LABEL,H,O,read,digest,atomic,stamp,check,collect,summary
from feedback_lateral_choice import select

LOCKS={'rl-wall-a':'aba70f2e11765d81d299d6736b5ffb91c364e9cdb470171b1c7c5a6679c31330',
       'rl-wall-b':'ac1fb0f296be2d3751abf58672db25fbb8e3af96ebe22e3bbaed943191cf25f7'}
TAGS={'rl-wall-eval':('Frozen RL policy','GalBot-rl-validation','contact_validation',12),
      'unwind-pairs':('Horizontal load during supported release','GalBot-release-xy','relief_pilot',8),
      'fixture-pairs':('Support check at nominal height','GalBot-fixture','fixture_pilot',8),
      'wrist-level':('Re-entry after measured wrist alignment','GalBot-wrist-level','shaft_pilot',8),
      'wrist-load':('Wrist load and reentry on the final wall','GalBot-wrist-load','shaft_pilot',8),
      'recheck-pairs':('Recovery under measured slip or stalled withdrawal','GalBot-surface-recovery','recovery_pilot',8),
      'finger-sense':('Finger feedback on the last wall','GalBot-finger-feedback','finger_pilot',8),
      'demo-down':('Expert downward stroke','GalBot-vertical','vertical_pilot',8)}
def trajectory(folder,h,f):
    if not f or f.get('contact')is None:return {}
    origin=next(r['tick']for r in h['wiped']if r['phase']=='sides_clear_x')+4
    touch=origin+f['contact']
    stop=origin+f['retreat'] if f.get('retreat')is not None else None
    with np.load(folder/'robot.npz')as z:
        tips=z['p'][:,1,:].astype('d')-.21*Rotation.from_quat(z['r'][:,1,:]).as_matrix()[:,:,0]
    assert touch%4==0 and touch//4<len(tips)
    i=touch//4
    info=dict(touch=touch,x_final_mm=float(tips[i,0]-h['seat_reference']['center'][0])*1000.)
    if i+6<len(tips)and (stop is None or stop>touch+24):
        info['dz24_mm']=float(tips[i+6,2]-tips[i,2])*1000.
    if 'lateral_choice'in f:
        t=f['lateral_choice']['tick']
        assert t%4==0 and 0<=t<=touch
        info['dx_mm']=float(tips[i,0]-tips[t//4,0])*1e3
    return info

def sign_p(win,loss):
    n=win+loss
    return min(1.,2*sum(math.comb(n,k) for k in range(min(win,loss)+1))/2**n)

def review(pairs):
    panel={0,1,2,3,12,13,14,15}
    taken=[(x,y)for x,y in pairs if x['pair']in panel]
    common=[(x,y)for x,y in taken if x['status']==y['status']=='decision']
    wins=sum(y['reward']>x['reward']for x,y in common)
    losses=sum(y['reward']<x['reward']for x,y in common)
    result='pending'if len(taken)<len(panel)else ('evidence to continue sampling'if wins>losses else 'stop after eight')
    return dict(result=result,arrived=len(taken),common=len(common),wins=wins,losses=losses,targets=sorted(panel))

def training():
    from feedback_contact_restart import collect,folder_for
    assert digest(R/'registered.json')==CODE
    spec=read(R/'registered.json')
    rows=[]
    for k,(tag,pin) in enumerate(LOCKS.items()):
        root=H/tag
        assert digest(root/'sources.json')==pin
        rr=collect(tag,spec['training'][24*k:24*k+24])
        job=(root/'job.id').read_text().strip()
        for i,v in enumerate(rr):
            if 'pair'not in v:continue
            folder=folder_for(tag,job,i,v)
            h=read(folder/'handoff.json')
            s=read(folder/'summary.json')
            f=next((r for r in h.get('sides',[])if r['face']=='y_pos'),None)
            rows.append(dict(**v,scene=s['scene'],arm=v['assigned'],scored=s['points'][LABEL],
                            **trajectory(folder,h,f)))
    pairs=group(rows)
    both=[p for p in pairs if all(v['status']=='decision'for v in p)]
    win=sum(y['reward']>x['reward']for x,y in both)
    loss=sum(y['reward']<x['reward']for x,y in both)
    lead=f"{len(pairs)}/24 training starts have both runs. Both reached the decision on {len(both)}. Shift better on {win}, tied on {len(both)-win-loss}, worse on {loss}."
    gate=review(pairs)
    if (R/'early-review.json').exists():
        plan=read(R/'early-review.json')
        assert plan['actor']==LOCKS and plan['registration']==CODE
        atomic(R/'early-outcome.json',json.dumps(gate,indent=1))
        print('Review',gate['arrived'],gate['result'])
    header=f"Early review   {gate['arrived']}/8 paired starts   ·   {gate['result']}"
    card=['# Training outcomes for the last wall','',stamp(),'',header,'',lead,'',
        'After observing three ties we added an early resource check on the first four pairs from each array. The remaining 16 need at least one rescue with a positive net reward difference among jointly eligible pairs to justify more training. This is a resource decision. A separate 12-start assessment would be required before any policy change.','',
        'The training reward requires a new +Y point and normal, retained withdrawal. Each start was assigned both actions before observation. Actions can diverge earlier even from the same seed. The same-start comparison below only shows a win or loss when both runs reached a decision. Unmatched eligibility is shown separately and remains in the training ledger.','',
        '| Start | No shift | Allow shift | Shift requested | Tip X travel, no shift / shift |',
        '|---:|---|---|---:|---:|']
    for x,y in pairs:
        def result(r):
            if r['status']!='decision':return r['status']
            return 'credited and clear'if r['reward']else 'credited only'if r['hit']else 'miss'
        card.append(f"| {x['scene']} | {result(x)} | {result(y)} | {mm(y.get('delivered_mm'))} | {mm(x.get('dx_mm'))} / {mm(y.get('dx_mm'))} |")
    card+=['','Tip X travel is the measured world-frame change from the eligible observation to first accepted contact. It includes approach motion and tracking errors. The requested value is the cumulative change in target. Differences in other task steps cannot be credited to this action.','',
           '[Training update](GalBot-contact-learning.md) · [Full task](GalBot-coordinated.md)','']
    store('GalBot-rl-pairs',card,rows)
    print(lead)
    return rows

def mm(x):return '—'if x is None else f'{x:.2f} mm'
def group(rows):
    out={}
    for r in rows:
        pair=out.setdefault(r['pair'],{})
        assert r['arm']not in pair
        pair[r['arm']]=r
    pairs=[(d[0],d[1])for _,d in sorted(out.items())if len(d)==2]
    assert all(a['scene']==b['scene']for a,b in pairs)
    return pairs

def store(stem,card,rows):
    atomic(O/(stem+'.md'),'\n'.join(card))
    atomic(O/(stem+'.json'),json.dumps(rows,indent=1,allow_nan=False))

def validation(tag):
    title,stem,family,n=TAGS[tag]
    root=H/tag
    if not (root/'job.id').exists():return
    job=(root/'job.id').read_text().strip()
    assert job.isdigit()
    manifest=read(root/'sources.json')
    assert all(digest(root/'source'/k)==v for k,v in manifest.items())
    assert digest(root/'plan.json')==manifest[str(root/'plan.json')]
    plan=read(root/'plan.json')
    assert len(plan)==n*2
    if tag=='rl-wall-eval':
        from feedback_contact_freeze import validation as setup
        from hybrid_launch import plan_for
        assert plan==setup(plan_for('whole-system')[0])
    else:
        from hybrid_launch import plan_for
        assert plan==plan_for(tag)
    rows=[]
    for i,c in enumerate(plan):
        a=check(root,i,job,c,True)
        if type(a)==str:continue
        folder=root/job/str(i)
        s=read(folder/'summary.json')
        assert not s['training_only'] and s['family']==family
        assert s['probe_pair']==c['probe_pair']==i//2 and s['probe_arm']==c['probe_arm']
        h=read(folder/'handoff.json')
        f=next((r for r in h.get('sides',[])if r['face']=='y_pos'),{})
        details={}
        if tag in ('finger-sense','wrist-load','wrist-level'):
            changes=[]
            if f.get('free_ticks'):changes.append('moving grip')
            if tag=='wrist-level' and f.get('prior_press'):
                details.update(aligned=False,attempted=True)
                assert f['prior_press']['deflection']['weak']
                assert f['retry_align']==f['prior_press']['clear']
                changes.append('align')
                if f.get('retry_abandoned') or f.get('approach') is None:
                    changes.append('no second approach')
                else:
                    last=f['settling'][-1]
                    assert last['ready']>=2 and last['t']==f['approach']
                    assert abs(last['dz'])<.008 and abs(last['normal'])<=.003
                    details['aligned']=True
            if f.get('prior_press') and (tag!='wrist-level' or details.get('aligned')):
                old=f['prior_press']
                assert old['reason']=='dwell' and old['retreat_distance']>.070
                assert old['clear']==f.get('retry_align',f['approach']) and 0<old['height']-f['height']<.0081
                changes.append('second pass')
                if tag in ('wrist-load','wrist-level'):
                    assert old['deflection']['weak']
                    tick=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4+f['approach']
                    event=a['events'].get(LABEL)
                    details.update(credited_after_retry=bool(event and event*50>tick),
                                   reentry=tick,contact_second=f.get('contact'),wall_s=event)
                    if details['credited_after_retry']:changes.append('new credit')
            applied=int(bool(changes))
        if tag=='demo-down':
            actions=f.get('vertical',{}).get('rows',[])
            applied=1000*sum(v['trim']for v in actions)
            assert 0<=applied<=4.0001 and all(4<=r['age']<=24 for r in actions)
        elif tag=='unwind-pairs':
            late=h.get('later') or {}
            actions=[v for v in late.get('install_log',[]) if 'unwind_m'in v]
            applied=1000*sum(v['unwind_m'] for v in actions)
            assert len(actions)<=3 and all(0<v['unwind_m']<=.005001 for v in actions)
            assert all(v['tick']==actions[0]['tick']+4*i and v['relieve']>0. for i,v in enumerate(actions))
            if actions:
                v=actions[0]
                assert v['phase']=='lower' and v['lag']>.060 and v['tip_lead']>.060 and v['xy']<=.025
            assert 0<=applied<=15.001
            details.update(attempts=len(actions),probe_mm=applied,
                       released=late.get('release') is not None,seated=bool(late.get('seated')))
        elif tag=='fixture-pairs':
            late=h.get('later') or {}
            probes=[r for r in late.get('install_log',[]) if 'fixture_probe' in r]
            applied=sum(r['fixture_probe'] for r in probes)*1000
            assert all(0<=r['fixture_probe']<=.001501 for r in probes)
            assert 0<=applied<=56.1
            details.update(attempts=len(probes),probe_mm=applied,
                       released=late.get('release') is not None,seated=bool(late.get('seated')))
        elif tag=='recheck-pairs':
            changes=[]
            if any(r.get('action')=='late_load' for r in h.get('floor_response',[])):
                changes.append('floor')
            changes+=sorted({r['action'] for r in h.get('press_retry',[]) if r.get('action')in ('pitch','roll')})
            changes+=sorted({r['clearance_change']for r in (h.get('later')or {}).get('install_log',[])
                                  if 'clearance_change'in r})
            applied=int(bool(changes))
        elif tag not in ('finger-sense','wrist-load','wrist-level'):
            applied=float(f.get('lateral_adjustment',0.))*1000
            action=f.get('lateral_choice')
            assert 0<=applied<=16.0001
            if action:
                assert action['probability']==1. and action['action']==int(select(c['probe_weights'],np.asarray(action['state'])))
            if applied:assert action and action['action']
        if not c['probe_arm']:assert applied==0.
        rows.append(dict(pair=i//2,arm=c['probe_arm'],scene=c['scene'],score=a['score'],flags=a['flags'],
                         credited=LABEL in a['events'],requested=applied,motion=(' + '.join(changes) or 'none')if tag in ('finger-sense','recheck-pairs','wrist-load','wrist-level')else mm(applied),path=a['summary'],**details,**trajectory(folder,h,f)))
    pairs=group(rows)
    totals=[sum(p[j]['score']for p in pairs)for j in (0,1)]
    walls=[sum(p[j]['credited']for p in pairs)for j in (0,1)]
    full=[sum(p[j]['score']==13 for p in pairs)for j in (0,1)]
    wins=sum(b['score']>a['score']for a,b in pairs)
    losses=sum(b['score']<a['score']for a,b in pairs)
    flags=sum(bool(r['flags'])for r in rows)
    active=sum(b['requested']>0. for a,b in pairs)
    lead=f'{len(pairs)}/{n} matched starts. Total {totals[0]} → {totals[1]}. +Y credited {walls[0]} → {walls[1]}. Full finishes {full[0]} → {full[1]}.'
    card=['# '+title, '',stamp(),'',lead,'',
        f'{wins} better, {len(pairs)-wins-losses} tied, {losses} worse. {active} changed targets and {flags} flagged runs. All paired outcomes count, including those with no opportunity to act.','',
        '| Start | Reference | Candidate | +Y reference / candidate | Target change | Measured Z over first 24 ticks, reference / candidate |',
        '|---:|---:|---:|---|---:|---:|']
    if tag in ('finger-sense','recheck-pairs','wrist-load','wrist-level'):
        card[-2]=card[-2].replace('Target change','Actual action').replace('Measured Z over first','Measured Z over most recent')
    for a,b in pairs:
        score=lambda r:"["+str(r['score'])+"/13]("+r['path']+")"
        hit=lambda r:'yes'if r['credited']else'no'
        card.append(f"| {a['scene']} | {score(a)} | {score(b)} | {hit(a)} / {hit(b)} | {b['motion']} | {mm(a.get('dz24_mm'))} / {mm(b.get('dz24_mm'))} |")
    if tag in ('fixture-pairs','unwind-pairs'):
        card=card[:-len(pairs)] if pairs else card
        card[-2]='| Start | Reference | Candidate | Opened after support | Additional request | Seated check |'
        hit_release=lambda x:'yes' if x['released'] else 'no'
        for a,b in pairs:
            card.append(f"| {a['scene']} | {score(a)} | {score(b)} | {hit_release(a)} / {hit_release(b)} | {mm(b['probe_mm'])} | {a['seated']} / {b['seated']} |")
        if tag=='unwind-pairs':
            card+=['','The request reduces a sideways lead under a supported release. Inspect activation before attributing any improvement to this mechanism.']
        else:card+=['','Three repeats at each of two previous stalls and one run each on two other starts. The probe can request a small downward adjustment. The usual support checks must pass before release.']
    if tag in ('wrist-load','wrist-level'):
        extra=sum(bool(b.get('credited_after_retry')) for a,b in pairs)
        entry=sum(bool(b.get('aligned'))for a,b in pairs) if tag=='wrist-level'else active
        card+=['',f'New final-wall credit after reentry occurred in {extra} of {entry} repeated attempts. This counts events after the second approach. The first approach can diverge between runs.']
    if len(pairs)==n and tag not in ("fixture-pairs","unwind-pairs"):
        card+=['',f'Two-sided exact sign test on non-tied total scores, p = {sign_p(wins,losses):.4f}. The sample is small.']
    cohort='Eight selected development starts'if n==8 else 'Twelve reserved starts excluded from the training ledger'
    if tag=='unwind-pairs':cohort='Eight paired trials on seven development starts'
    if tag=='fixture-pairs':cohort='Eight paired trials on four development starts'
    card+=['',cohort+'. Scores are from the first episode of fresh participant sessions. The treatment never receives evaluator events. A missing measurement can mean no sustained contact. Negative Z indicates downward motion.','']
    store(stem,card,rows)
    print(title,lead,active,flags)
if __name__=='__main__':
    training()
    for tag in TAGS:validation(tag)

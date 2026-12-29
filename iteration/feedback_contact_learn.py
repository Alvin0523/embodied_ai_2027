"""One decision, one delayed outcome, one on-policy policy gradient step.

Only the training ledger reaches this file. Outcomes are read after the
participant has stopped. It is deliberately absent from the packaged client.
"""
from collections import Counter
from pathlib import Path
import json,sys,hashlib
import numpy as np
from feedback_paired import read,H,check,O,atomic,digest
from feedback_lateral_choice import FEATURES,select
from confirm_watch import stamp
R=H.parent/'contact-learning'
CODE='a91f55b93479fc8bd38abd5f1d29debdd0bbc91c3ab83cca4835cc871f9ad1de'
LABEL='4b_wipe_wall_y_pos'


def gradient(rows):
    # Prediction is 0.5 for every state under the randomized actor. Thus
    # grad log pi(a|x) = (a - 0.5)x. Pair order is randomized in advance.
    if not rows:return np.zeros(len(FEATURES))
    x=np.asarray([r['state']for r in rows],float)
    a=np.asarray([r['action']for r in rows],float)
    y=np.asarray([r['reward']for r in rows],float)
    assert x.shape==(len(rows),len(FEATURES)) and np.isfinite(x).all()
    assert (abs(x)<=1).all() and np.isin(a,[0.,1.]).all()and np.isin(y,[0.,1.]).all()
    assert all(r['probability']==.5 for r in rows)
    return x.T@((a-.5)*(y-.5))/len(rows)


def fit(rows):
    vector=4.*gradient(rows)
    return vector / max(1.,np.linalg.norm(vector))


def trial(root,job,i,cfg):
    assert cfg.get('interface')=='participant' and cfg.get('development_group')=='randomized_training'
    reply=check(root,i,job,cfg,True)
    if type(reply)==str:return dict(status=reply)
    folder=root/str(job)/str(i)
    s=read(folder/'summary.json')
    assert s['training_only'] and s['family']=='contact_training' and s['learning_draw']==cfg['learn_draw']
    h=read(folder/'handoff.json')
    f=next((r for r in h.get('sides',[])if r['face']=='y_pos'),None)
    extra=dict(pair=cfg['learn_pair'],assigned=cfg['learn_draw'],key=job+'_'+str(i))
    if reply['flags']:return dict(status='failed checks',**extra)
    if f is None or 'lateral_choice'not in f:
        return dict(status='no free approach',**extra)
    choice=f['lateral_choice']
    assert choice['action']==cfg['learn_draw'] and choice['probability']==.5
    move=float(f.get('lateral_adjustment',0.))
    assert 0.<=move<=.0160001 and (choice['action']or move==0.)
    assert choice['tick']<=s['steps']
    # An adverse outcome is zero, including a missed wall, an overload,
    # an unrecovered grasp or insufficient time for normal withdrawal.
    hit=reply['events'].get(LABEL)
    prior=hit is not None and hit*50<=choice['tick']
    if prior:return dict(status='credited before choice',**extra)
    earned=bool(hit is not None)
    clear=bool(f['reason']=='dwell' and f['clear']is not None
                and f.get('retreat_distance',0.)>.070)
    ok=bool(s['verified_sponge']and not (s['unsupported']or s['premature']))
    reward=int(earned and clear and ok)
    return dict(**extra,**choice,status='decision',delivered_mm=move*1000.,
                hit=earned,clear=clear,reward=reward,withdrawal=f.get('reason'))


def collect(tag,records):
    root=H/tag
    if not(root/'job.id').is_file():return []
    plan=read(root/'plan.json'); job=(root/'job.id').read_text().strip()
    manifest=read(root/'sources.json')
    assert len(plan)==len(records) and job.isdigit()
    assert digest(root/'plan.json')==manifest[str(root/'plan.json')]
    assert all(digest(root/'source'/k)==v for k,v in manifest.items())
    assert manifest[str(R/'registered.json')]==CODE
    result=[]
    for i,(cfg,r)in enumerate(zip(plan,records)):
        assert cfg['scene']==r['start']and cfg['learn_pair']==r['pair']and cfg['learn_draw']==r['arm']
        result.append(trial(root,job,i,cfg))
    return result


def summary(rows):
    # Do not learn when the faster arm of a pair has arrived first.
    by_pair=Counter(r['pair'] for r in rows if 'pair'in r)
    active=[r for r in rows if r['status']=='decision'and by_pair[r['pair']]==2]
    details=[]
    for a in (0,1):
        subset=[r for r in active if r['action']==a]
        u=len(subset)
        details.append([a,u,sum(r['hit']for r in subset),sum(r['reward']for r in subset),
                        float(np.mean([r['delivered_mm']for r in subset]))if u else 0.])
    return active,details


def publish():
    spec=read(R/'registered.json')
    assert digest(R/'registered.json')==CODE
    a=collect('rl-wall-a',spec['training'][:24])
    b=collect('rl-wall-b',spec['training'][24:])
    rows=a+b
    active,totals=summary(rows)
    # This running estimate is a training diagnostic. It is never read by
    # the participant and must not be compared to the complete rollout scores.
    weights=fit(active)
    by_state=Counter(r['status']for r in rows)
    arrived=sum(1 for r in rows if 'pair'in r)
    out=dict(weights=weights.tolist(),features=FEATURES,records=rows,
             trial_only=True,complete_pairs=sum(1 for k in Counter(r['pair'] for r in rows if 'pair'in r).values()if k==2),
             chosen_updates=len(active),register=CODE)
    atomic(R/'running-estimate.json',json.dumps(out,indent=1))
    lead=f'{arrived}/48 assigned training episodes returned. {len(active)} eligible decisions from returned pairs. {by_state["no free approach"]} had no decision.'
    card=['# Last-wall reinforcement learning','',stamp(),'',lead,'',
          'One randomized decision per eligible episode. The same 24 new starts receive both options in randomized order. An action can only shift the hand before contact. The controller keeps checking visibility, grip, travel and pressure. Earlier motions use the same policy. No simulator score goes to the robot.',
          '','| Action | Decisions | Wall credited | Credited and clear | Mean shift |',
          '|---|---:|---:|---:|---:|']
    for a,n,h,k,m in totals:
        desc='No shift'if a==0 else 'Allow up to 16 mm'
        card.append(f'| {desc} | {n} | {h} | {k} | {m:.2f} mm |')
    card+=['','The reward is one only if the simulator records that wall after the decision, the robot retained the sponge through approach, and it withdrew normally. Overload, loss of grip and timeouts count as zero for actions already taken.',
           '','A single REINFORCE update at probability 0.5 uses shoulder clearance, height error, gripper angle and sideways tracking error. The separate set of 12 starts is for evaluating a frozen policy. This training comparison cannot establish any increase in the full task score.',
           '','[Training record](GalBot-contact-learning.json) · [Full task](GalBot-coordinated.md) · [Packaged clients](GalBot-package-matched.md)','']
    atomic(O/'GalBot-contact-learning.md','\n'.join(card))
    atomic(O/'GalBot-contact-learning.json',json.dumps(out,indent=1))
    print(lead,totals)
if __name__=='__main__':publish()

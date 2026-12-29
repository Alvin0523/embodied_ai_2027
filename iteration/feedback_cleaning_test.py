"""Check how the combined policy would react to the first two specific errors.

Recorded measurements can establish eligibility only. They cannot demonstrate
closed-loop improvement, which requires separate from-reset trials.
"""
import numpy as np
from types import SimpleNamespace
from feedback_pair_worker import cases
from hybrid_launch import H,plan_for,read
from feedback_wipe import defer_touch
from feedback_exit import Progress
from g1_world_codec import observe
from scipy.spatial.transform import Rotation as R
from galbot_client.hybrid_backend import Profile


def sample(index):
    root=H/'whole-preshape'/'104324'/str(index)
    s=read(root/'summary.json')
    assert not any(s.get(k) for k in ('assisted','unsupported','premature'))
    h=read(root/'handoff.json')
    with np.load(root/'robot.npz') as z:
        q,p,r,action=[z[k]for k in ('q','p','r','prev')]
    _,B=observe(q,p,r)
    tip=p[:,1]-.21*R.from_quat(r[:,1]).as_matrix()[:,:,0]
    lead=(B[:,:3,:3]@action[:,7:10,None])[:,:,0]+B[:,:3,3]-p[:,1]
    gate={a['tick']:a for a in h['gate']}
    origin=next(k['tick']for k in h['wiped']if k['phase']=='sides_clear_x')+4
    center=np.array(h['seat_reference']['center'])
    return h,tip,lead,B[:,:2,3],gate,origin,center


def approach():
    h,p,lead,_,gate,t0,center=sample(0)
    f=next(r for r in h['sides']if r['face']=='y_pos')
    # The controller adds prior_press after the first withdrawal. Replay
    # just that original attempt, even when re-alignment was abandoned.
    if f.get('prior_press'):
        f=dict(f['prior_press'],face='y_pos')
    a=t0+f['approach']
    t=t0+f['contact']
    load=gate[a]['angle']
    readings=[]
    for k in range(t-16,t+1,4):
        i=k//4
        readings.append([p[i,1]-p[i-1,1],lead[i,1],abs(gate[k]['angle']-load)])
    raw=[gate[k]for k in range(t-20,t+1,4)]
    depth=p[t//4,1]-center[1]
    assert defer_touch(dict(f),t-t0,depth,readings,raw)
    assert not defer_touch(dict(f),t-t0,depth,readings,raw[:-1]+[dict(raw[-1],fresh=False)])
    print('Early contact on final wall',round(depth*1000,2),'mm, earlier motion still present')


def clear():
    h,p,lead,base,gate,t0,center=sample(3)
    t=h['wipe'][-1][0]
    assert t-t0==264
    inner=center[:2]+[.155,-.18]
    distance=np.linalg.norm(p[:,:2]-inner,axis=1)
    ctl=Progress([])
    def retained():
        return all(gate[k]['state']=='held' and gate[k]['fresh'] and gate[k]['aligned']
                   for k in range(now-20,now+1,4))
    side=SimpleNamespace(faces=[],phase='clear_x',stage=0,halt=None,load=gate[t0]['angle'],
                         gate=SimpleNamespace(retained=retained))
    for now in range(t-80,t+1,4):
        j=now//4
        side.body_step=float(np.linalg.norm(base[j]-base[j-1]))
        ok=ctl.clear(side,now-t0,float(distance[j]),lead[j],gate[now])
    assert ok
    print('Withdrawal still moving',round(1000*distance[t//4],2),'mm left, prior speed and grip verified')


def main():
    root=plan_for('whole-preshape')
    combined=plan_for('whole-cleaning')
    assert len(combined)==len(root)==20
    assert all(a==dict(b,glide=True,withdraw_progress=True) for a,b in zip(combined,root))
    for i in range(10):assert cases(combined,i)==(2*i,2*i+1)
    Profile(wall='verified',wrist_response=True,surface_checks=True,glide=True,
            withdraw_progress=True,preshape=True,approach_planner='pocket')
    recontact=plan_for('whole-recontact')
    by_scene={r['scene']:r for r in combined}
    assert len({r['scene'] for r in recontact})==len(by_scene)==20
    for r in recontact:
        assert r==dict(by_scene[r['scene']],calibrated_retry=True)
        assert r['surface_checks'] and r['wrist_response'] and r['wallctl']=='verified'
        assert not any(r.get(k) for k in ('retry_after_pressure','settle_entry','free_roll'))
    for i in range(10):assert cases(recontact,i)==(2*i,2*i+1)
    Profile(wall='verified',wrist_response=True,surface_checks=True,glide=True,
            withdraw_progress=True,preshape=True,approach_planner='pocket',calibrated_retry=True)
    approach()
    clear()


if __name__=='__main__':main()

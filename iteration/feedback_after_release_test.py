"""Verify that only measured, fully open recovery states authorize new commands."""
import copy
import json
import sys
from hybrid_install import early_reload,Withdrawal
from pathlib import Path
import numpy as np
from night_close_policy import feedback,Approach,can_realign,WHEELS
from hybrid_launch import H,read,plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile

def eligibility(name,j,n):
    d=H/name/str(j)/str(n)
    h=read(d/'handoff.json')
    l=h['later']
    assert l['seated']
    release=l['release']
    t=next(v['tick']for v in l['transitions']if v['phase']=='side approach')
    with np.load(d/'robot.npz')as dat:
        q,p,r,g,prev=(dat[k]for k in ('q','p','r','g','prev'))
    def obs(t):
        i=t//4
        return dict(joint_pos=q[i],eef_pos=p[i],eef_quat=r[i],gripper_pos=g[i])
    w=Approach((),None,release,'press')
    for u in range(release-24,t,4):w.capture(obs(u),u)
    z=feedback(obs(t))
    # The policy holds four wheel speeds. The public echo stores base twist.
    with np.load(d/'trace.npz')as a:out=a['cmd'][t-1].copy()
    assert len(out)==20 and np.allclose(prev[t//4,:16],out[:16],atol=2.e-5) and not out[16:].any()
    print(name,j,n,w.clear,t,w.history[-1]['tick'],can_realign(z,out,w.origin,w.anchor,w.history,t))
    return w,z,out,t


def plan_check():
    base={r['scene']:r for r in plan_for('whole-verified')}
    late=plan_for('whole-release')
    assert len(late)==len(base)==20
    for i in range(10):assert cases(late,i)==(2*i,2*i+1)
    for r in late:assert r==dict(base[r['scene']],post_release=True)
    Profile(post_release=True,insertion='reactive',release_guard='unwind')
    for fields in ({},dict(insertion='reactive'),dict(release_guard='unwind',insertion='pose')):
        try:Profile(post_release=True,**fields)
        except ValueError:continue
        raise AssertionError(fields)


def yaw_check():
    for name,j,n,blocked in [('whole-verified',102702,15,True),
            ('whole-support',102642,14,True),('unwind-pairs',102750,8,True),
            ('whole-verified',102702,1,False)]:
        w,z,out,t=eligibility(name,j,n)
        prior=copy.copy(w)
        prior.begin(z,out,t)
        assert (prior.cause=='mobile handoff drift')==blocked
        w.post_release=True
        w.begin(z,out,t)
        assert w.handoff and not w.cause
        assert bool(getattr(w,'restore_yaw',False))==blocked
        if not blocked:continue
        # Reject stale feedback, missing room, closed fingers and load.
        prev=copy.deepcopy(w.history)
        prev[-1]['tick']-=4
        assert not can_realign(z,out,w.origin,w.anchor,prev,t)
        bad=out.copy();bad[16:]=.02
        assert not can_realign(z,bad,w.origin,w.anchor,w.history,t)
        for key,delta in [('root',[.05,0.,0.]),('grip',[0.,.05]),
                       ('wrist',np.array([[0.,0.,.06],[0.,0.,0.]])),
                       ('tip',np.array([[0.,0.,0.],[0.,0.,-.08]]))]:
            test=dict(z)
            test[key]=z[key]+delta
            assert not can_realign(test,out,w.origin,w.anchor,w.history,t)
        # Simulate an ideal odometry response solely to test heading logic.
        pz=dict(z,tip=w.poses[9].copy())
        mr=copy.copy(w)
        mr.vprev=w.vprev.copy()
        mr.stage='drive'
        mr.since=t
        pose=np.array([.029,0.,.12])
        assert mr.yaw_limit>.06
        pose[2]=mr.yaw_limit-.012
        for i in range(39):
            command=out.copy();command[16:]=0.
            mr.restore(command,pz,pose,np.array([.01,.01]),t+4*i)
            assert not mr.cause and np.max(np.abs(command[16:]))<=.151
            assert np.allclose(command[16:],WHEELS@mr.vprev,atol=1.e-6)
            assert not mr.vprev[:2].any() and np.array_equal(out[:16],command[:16])
            pose[2]+=mr.vprev[2]*.08
            if not mr.restore_yaw:break
        assert not mr.restore_yaw and abs(pose[2])<=.025 and not command[16:].any()
        for drift in ([.041,0.,.08],[.0,.0,.20]):
            q=copy.copy(w)
            q.stage='drive';q.since=t
            command=out.copy()
            q.restore(command,pz,np.array(drift),np.array([.01,.01]),t)
            assert q.cause and not command[16:].any()


def relief_check():
    clean=np.array([[i,-.023,.02,.009,-.015,.018]for i in (40,44,48,52)])
    assert early_reload(clean,52,True,.02,.012)
    assert not early_reload(clean,52,False,.02,.012)
    assert not early_reload(clean,52,True,-.02,.012)
    assert not early_reload(clean,52,True,.02,.006)
    for i,v in enumerate([48,-.01,.05,.04,-.003,.06]):
        corrupt=clean.copy()
        corrupt[-1,i]=v
        assert not early_reload(corrupt,52,True,.02,.012)
    for i in range(6):
        corrupt=clean.copy()
        corrupt[1,i]=np.nan
        assert not early_reload(corrupt,52,True,.02,.012)
    w=Withdrawal()
    for t in range(40,124,4):
        prior=np.array([.5,.1,1.1])
        trial=prior+[0.,0.,.002]
        action=w.update(t,np.array([.012,.001,.023]),.009,-.015,.018,prior,prior,trial,0,True,
                        reload=(True,.03,.015))
        if t<52 or t>=92:assert action is None
        else:
            assert action=='unload_reload' and abs(trial[2]-prior[2]+.002)<1.e-7
            assert np.array_equal(prior[:2],trial[:2])


def historical(out):
    for name in ('window','extra'):
     cases=json.loads((out/('GalBot-release-'+name+'.json')).read_text())
     changed=[]
     for row in cases:
        w=Withdrawal()
        g,tip,lead,err,ang=map(lambda k:np.asarray(row[k]),('grip','shift','tiperr','wristerr','ang'))
        fresh=clear=0
        for k in range(9,31):
            t=(k-8)*4
            clear=clear+1 if abs(g[k])<.45 else 0
            if abs(g[k])<.001:fresh=1
            if clear<6:continue
            prior=np.zeros(3)
            request=np.array([0.,0.,.005])
            reload=(fresh,ang[k,1]/1000.,err[k,2]/1000.)
            action=w.update(t,-tip[k]/1000.,g[k],-lead[k,2]/1000.,np.linalg.norm(err[k])/1000.,
                np.zeros(2),prior,request,0,abs(g[k])>.002,reload=reload)
            if action=='unload_reload':
                assert t in (52,56)
                assert request[2]<0 and request[2]>=-.002 and abs(request[0])+abs(request[1])==0.
                assert request[2]+err[k,2]/1000.>=.004-1e-8 and request[2]+lead[k,2]/1000.>=.006-1e-8
                changed.append((row['tag'],t,row['fail'],row['trap']))
                break
     assert all(fail for _,_,fail,_ in changed)
     print(name,len(cases),'early relief requests',len(changed),'at known stalls',sum(int(x[-1])for x in changed))



if __name__=='__main__':
    plan_check()
    yaw_check()
    relief_check()
    if len(sys.argv)>1:historical(Path(sys.argv[1]))
    print('Guard checks, forward lift bounds, heading-only recovery and untouched comparison passed')

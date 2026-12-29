"""Public-trace audit of the first adapted withdrawal. No post-change score claims."""
from hybrid_install import Withdrawal,raised_drift,open_stalled,rebase_step
from hybrid_wipe import _measured
from feedback_paired import H,read
import numpy as np
from collections import Counter

def replay(folder,log):
    if not log.get('release'):return
    rows=log.get('install_log',[])
    at=log['release']
    origin=np.array(next(r['tip']for r in rows if r['tick']==at))
    quiet=0; samples=[]
    for row in rows:
        if row['tick']<=at:continue
        tip=np.array(row['tip'])
        dt=row['tick']-at
        h=tip[2]-origin[2]
        g=row['grip']
        quiet=quiet+1 if h>=.08 and abs(g)<.45 else 0
        if row['phase']!='withdraw':continue
        samples.append((dt,h,float(np.linalg.norm(tip[:2]-origin[:2])),g,row['lag'],row['error']))
        if not (quiet>=12 and raised_drift(samples[-12:],dt) or open_stalled(samples[-21:],dt)):continue
        a=Withdrawal()
        t=row['tick'];i=t//4
        with np.load(folder/'robot.npz') as z:
            obs=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
        with np.load(folder/'trace.npz') as z:cmd=z['cmd']
        tips,local,root,basis=_measured(obs)
        offset=basis.T@(origin-tips[1])
        if not np.allclose(tips[1],tip,atol=.00001):raise ValueError('tip mismatch')
        a.samples.extend(samples[-21:-1])
        opened=cmd[at,7:9];prior=cmd[t-1,7:10]
        out=cmd[t,7:10].copy()
        mode=a.update(dt,offset,g,row['lag'],row['error'],opened,prior,out,quiet,False)
        if not mode:continue
        assert np.linalg.norm(out-local)<.095 and np.max(abs(out[:2]-prior[:2]))<=.002501
        if mode=='world_clearance':
            assert -offset[2]>.09 and (out[:2]-prior[:2])@offset[:2]>0 and quiet>=12
        else:
            assert mode=='unload_open' and out[2]-prior[2]>row['lag']
            assert -.002001<=out[2]-prior[2]<=0
        return mode,t

def scan():
    counts=Counter()
    changes={}
    for p in H.glob('*/*/*/summary.json'):
        if not p.parent.parent.name.isdigit():continue
        if int(p.parent.parent.name)>101940 and p.parent.parent.parent.name not in ('demo-down','guarded-trial'):continue
        if not (p.parent/'handoff.json').is_file():continue
        s=read(p)
        if s['assisted'] or s['premature'] or s['unsupported']or not s.get('verified_sponge'):continue
        data=read(p.parent/'handoff.json').get('later')or{}
        if not data.get('install_log') or not data.get('release'):continue
        action=replay(p.parent,data)
        if action:changes[str(p.parent.relative_to(H))]=action
        counts[action[0]if action else 'unchanged',bool(data.get('seated'))]+=1
    print(counts,changes)
    assert changes['guarded-trial/102234/0'][0]=='world_clearance'
    assert changes['demo-down/102186/2'][0]=='unload_open'
    assert 'whole-next/101674/17'not in changes

def bounds():
    hand=Withdrawal()
    p=np.array([.18,.15,.97])
    opened=p[:2].copy()
    for t in range(0,624,4):
        request=p.copy()
        info=hand.update(t,np.array([.056,.015,-.115]),0.,-.014,.015,opened,p,request,20,False)
        assert bool(info)==(t>=136)
        assert np.linalg.norm(request[:2]-p[:2])<=.002501
        assert hand.used<=.0500001
        p=request
    assert abs(hand.used-.05)<.00001
    request=p.copy()
    assert hand.update(624,np.array([.056,.015,-.120]),.016,-.014,.015,opened,p,request,22,False)=='clearance_wait'
    assert np.array_equal(p,request)
    hand=Withdrawal()
    for t in range(400,624,4):
        request=p.copy()
        issue=hand.update(t,np.array([.001,.002,.02]),.011,-.015,.016,opened,p,request,0,False)
        assert bool(issue)==(520<=t<560)
    print('Release motion, re-entry, lift error, quiet fingers and clamp budget passed.')

if __name__=='__main__':bounds();scan()

"""Load relief uses participant measurements. Labels only summarize the offline replay."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np

from feedback_pair_worker import cases
from hybrid_install import MountCompliance
from hybrid_launch import read,plan_for
from galbot_client.hybrid_backend import Profile


def plan():
    base={r['scene']:r for r in plan_for('whole-transit')}
    runs=plan_for('whole-mount')
    assert len(runs)==len(base)==20
    for i in range(10):assert cases(runs,i)==(2*i,2*i+1)
    for a in runs:assert a==dict(base[a['scene']],soft_mount=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,soft_mount=True,
              release_guard='unwind',insertion='reactive')
    Profile(**opts)
    for update in (dict(release_guard='both'),dict(soft_mount=1)):
        try:Profile(**{**opts,**update})
        except ValueError:continue
        raise AssertionError(update)


def guards(p):
    rows=[dict(tick=4*i,phase='lower',tip=[0.,0.,.55],lag=.080,grip=1.56,xy=.034,error=.07)
          for i in range(24)]
    args=dict(above=.031,angle=.196,wrist=np.array([.033,.0]),lead=np.array([.074,.0]),
              delta=np.array([.035,.0]),residual=np.array([.038,.0]),fall=.36,profile=p)
    for item in (dict(angle=.099),dict(above=.093),dict(fall=.11),dict(angle=np.nan),
                 dict(wrist=np.array([-.03,0.])),dict(lead=np.array([-.07,0.])),
                 dict(residual=np.array([0.,.08]))):
        assert MountCompliance().step(rows[:4],**{**args,**item}) is None
    for edit in (dict(phase='carry'),dict(tick=8),dict(lag=.001),dict(grip=.03),dict(xy=.021),
                 dict(tip=[0.,0.,.565])):
        assert MountCompliance().step(rows[:3]+[{**rows[3],**edit}],**args)is None
    test=MountCompliance()
    dz=[test.step(rows[:i],**args)or 0. for i in range(4,24)]
    assert max(dz)<=p['lower_step']*.25 and min(dz)>=0. and 0.<sum(dz)<=.04500001
    assert test.done and not dz[-1]
    for edit in (dict(angle=.043),dict(wrist=np.array([-.03,0.]))):
        test=MountCompliance()
        assert test.step(rows[:4],**args)>0
        assert test.step(rows[:5],**{**args,**edit})is None
        assert test.step(rows[:6],**args)is None
    test=MountCompliance()
    assert test.step(rows[:4],**args)>0 and test.step(rows[:6],**args)is None


def archive(p,file):
    c=Counter()
    for path,v in read(file).items():
        a=v['rows']
        ctl=MountCompliance()
        first=None
        for i,r in enumerate(a):
            if 'relieve' in r or 'fixture_probe' in r:break
            if not (.025<r['xy']<.043 and .040<r['lag']<.091):continue
            dz=ctl.step(a[max(0,i-3):i+1],-r['goal'][2],np.linalg.norm(r['tilt']),
                        np.array(r['wrist'][:2]),np.array(r['lead'][:2]),np.array(r['goal'][:2]),
                        np.array(r['actual_goal'][:2]),v['peak']-r['tip'][2],p)
            if dz is not None:
                assert 0.<dz<.004 and r['lag']-dz>=2*p['lower_step']
                first=r['tick']
                break
        label=('seated'if v['seated']else 'relief'if v['reason']in
               ('fixture moved during pressure relief','persistent downward lag at release')
               else 'other')
        c[label,first is not None]+=1
        if 'whole-release/103853/5' in path:assert first and first<a[-1]['tick']
    print('Previously recorded placement outcome and changed command',c)


if __name__=='__main__':
    p=read(Path('out/recheck/intent-install/profile.json'))
    plan()
    guards(p)
    if len(sys.argv)>1:archive(p,Path(sys.argv[1]))
    print('Mount relief, command bounds, stale data and fixed profile passed')

"""Check the lateral slip detector, reorientation caps and reset using public tracks."""
from pathlib import Path
import json
from types import SimpleNamespace as S
import numpy as np
from scipy.spatial.transform import Rotation as R
from hybrid_wipe import _measured
from feedback_press_retry import Again
from feedback_paired import H,read


def example(path,debug=False):
    d=H/path
    h=read(d/'handoff.json')
    g={a['tick']:a for a in h['gate']}
    e={r['phase']:r['tick']for r in h['wiped']}
    if not all(k in e for k in ('wall','dwell','exit','lower')):return None
    b=e['dwell']
    wall=e['wall'];seat=e['seat']
    end=e.get('withdrawn',e['exit']+204)
    with np.load(d/'robot.npz')as z:
        points={k:z[k]for k in ('q','p','r','g')}
    with np.load(d/'trace.npz')as z:cmd=z['cmd']
    def obs(t):
        i=t//4
        return dict(joint_pos=points['q'][i],eef_pos=points['p'][i],eef_quat=points['r'][i],gripper_pos=points['g'][i])
    point=lambda t:_measured(obs(t))[0][1]
    p=S(depart=point(wall),side_load=g[wall]['angle'],load=g[e['lower']]['angle'],
        origin=np.asarray(h['seat_reference']['center']),bottom=point(seat)[2],
        halt=None,wall_touch=b,wall=wall,age=b+4,phase='dwell')
    w=S(pressure=p,gate=S(),failed=None,sides=None,done=False,near=S(total=0.))
    f=Again()
    for t in range(b,end,4):
        if t not in g or t>=len(cmd):break
        past=[g.get(i,{})for i in range(t-20,t+1,4)]
        w.gate.retained=lambda:all(s.get('fresh')and s['aligned']and s['state']=='held'for s in past)
        w.diag=t
        p.age=t+4
        p.phase='exit'if t>=e['exit']else'dwell'
        w.near.total=next((s['bias']for s in reversed(h.get('near')or[]) if s['t']<=t),0.)
        a=cmd[t-1].copy()
        row=cmd[t].copy()
        o=obs(t)
        out=f.apply(w,o,a,row,g[t])
        if f.started is not None:
            assert f.flag and p.phase=='exit' and t>e['exit']
            np.testing.assert_array_equal(out[:10],np.r_[row[:7],a[7:10]])
            np.testing.assert_array_equal(out[14:],row[14:])
            assert 0<f.spent<=.020
            if debug:
                print('start',path,t,round(f.log[-2]['retreat'],3),f.log[-2]['initial'])
            return f,w,a,out,o,g[t]
        np.testing.assert_array_equal(out,row)
    return None


def check():
    # Use a real unloaded pose. A synthetic tracking servo follows the
    # accepted command. This checks logic and does not forecast contact.
    import feedback_press_retry as module
    from unittest.mock import patch
    tr=example('look-both/101629/4',True)
    assert tr is not None
    f,w,a,out,o,s=tr
    tips,local,root,frame=_measured(o)
    w.departure=S(since=4,history=[None])
    w._stage=lambda name:None
    p=w.pressure
    t0=w.diag
    from copy import deepcopy
    with patch.object(module,'_measured',lambda o:(tips,out[7:10].copy(),root,frame)):
        for age in range(4,72,4):
            w.diag=t0+age
            p.age=w.diag+4
            s=dict(s,tick=w.diag)
            desired=frame@R.from_quat(out[10:14]).as_matrix()*[1.,-1.,-1.]
            o['eef_quat'][1]=R.from_matrix(desired).as_quat()
            a=out
            if age==4:
                veto=deepcopy(f)
                assert np.array_equal(veto.apply(w,o,a,a,dict(s,fresh=False)),a)
                assert veto.closed
            out=f.apply(w,o,a,a,s)
            assert f.spent<=.130001
            np.testing.assert_array_equal(a[7:10],out[7:10])
            if f.closed:break
    assert f.closed and f.log[-1]['action']=='rearm' and f.ready>=3
    assert p.wall_touch is None and p.wall is None and p.phase=='settle'
    assert w.settled==0 and w.departure.since is None and not w.departure.history
    assert f.rearmed and f.reference is not None
    for offset,expected in ((-.025,.010),(-.008,.008),(.001,0.)):
        test=deepcopy(f)
        p.phase='wall'
        p.depart=np.array([.203,-.109,f.reference+offset])
        target=p.depart.copy()
        assert test.apply(w,o,a,out,s) is out
        np.testing.assert_allclose(p.depart,target+[0.,0.,expected],atol=1.e-7)
        assert not test.rearmed
        assert test.apply(w,o,a,out,s) is out
        np.testing.assert_allclose(p.depart,target+[0.,0.,expected],atol=1.e-7)
    assert example('release-both/101598/1')is None
    print('Single re-arm, inactive control, stale view and new-contact checks passed.')


if __name__=='__main__':check()
